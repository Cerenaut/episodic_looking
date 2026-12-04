"""
Where does the RL STM's bias damage old classes? (Dave 4 Dec 2026: explore the STM bias and per-cell weight norms.)

Runs a run_cifar configuration (classification, --model cls) through its pre-training and the first --steps exposures
of the first introduced pair, then inspects the STM (no learning), at the point where old-class accuracy is lowest
(F3/F4: ~32-192 exposures into the pair, recovering at the STM reset):

  per group of evaluation images (old = pre-training classes, new = the pair; 100 images per class):
    acc_sys / acc_ltm   accuracy with and without the STM bias
    flip                fraction whose answer the bias changes
    bias_abs            mean |bias| (policy mean, last step) and gain_sat: fraction of features with |tanh(bias)| > .9
    cos_new             cosine of the image's bias with the mean bias of the new pair's images
    trained_overlap     cells of the image's actor clique that the STM has used (encoder active count > 0)
  the actor's final-layer input decomposition for these images: norm of the shared output bias vs the summed cell
  contributions, and the share of the largest single cell's contribution
  per actor cell: outgoing (output-layer column) and incoming (first-layer row) weight norms, trained vs untrained

    PYTHONPATH=. python -m single_stream.stm_bias_probe --steps 128 --out <dir> <run_cifar args, without --out>
"""
import argparse
import json
import os

import numpy as np
import torch

from single_stream import cifar
from single_stream.datasets import StreamDataset
from single_stream.preprocessor import featurize, load_checkpoint
from single_stream.run_cifar import parse_args
from single_stream.run_stream import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=128, help="exposures of the first pair before probing")
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--refit", action="store_true", help="refit the key whitening on the current LTM buffer before probing")
    own, rest = p.parse_known_args()
    args = parse_args(rest + ["--out", own.out])
    os.makedirs(own.out, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    pair = tuple(int(v) for v in args.pair.split(","))
    data = cifar.load_cifar100(args.cifar_root)
    x_file, fine, coarse = data["train"]
    tr, va = cifar.validation_split(fine, args.val_per_class, args.split_seed)
    sched = cifar.make_schedule(pair, fine, coarse, tr, args.seed, args.cluster_size, args.pretrain_epochs,
                                args.share, args.paired,
                                None if args.first_pair is None else tuple(int(v) for v in args.first_pair.split(",")))
    stream = sched["stream"]
    pre_len = sched["phases"][0]["length"]
    args.stm_delay = args.head_delay = pre_len
    classes = sched["pretrain"] + sched["introductions"]
    pre = load_checkpoint(args.preproc)
    rows = tr[np.isin(fine[tr], classes)]
    row_of = {int(i): k for k, i in enumerate(rows)}
    x_tr = featurize(pre, x_file[rows])
    y_tr = cifar.label(coarse[rows], pair)
    model = build_model(args, StreamDataset(x_tr, y_tr, fine[rows], 2, "train"), (pre.num_tokens, pre.channels))
    for idx in stream[:pre_len + own.steps]:
        r = row_of[int(idx)]
        model.observe(x_tr[r:r + 1], y_tr[r:r + 1])

    if own.refit:
        model.fit_key_conditioning()
    new = sched["phases"][1]["new"]
    rng = np.random.default_rng(0)
    groups = {"old": sched["pretrain"], "new": list(new)}
    stm, m = model.stm, model.stm.model
    actor = m.model_actor
    mlp = actor.get_model(0)
    last = mlp.layers[-1]
    captured = {}
    hook = last.register_forward_hook(lambda mod, inp, out: captured.__setitem__("h", inp[0].detach()))
    used = actor.active_count > 0
    res = {"steps": own.steps, "stm_episodes": stm.episodes, "cells_used": float(used.float().mean())}
    biases, cliques = {}, {}
    for name, fs in groups.items():
        ev = np.concatenate([rng.choice(va[fine[va] == f], own.per_class, replace=False) for f in fs])
        x = featurize(pre, x_file[ev])
        y = cifar.label(coarse[ev], pair)
        with torch.no_grad():
            out = stm.episode(x)
            h = captured["h"]  # the last step's final-layer input (masked hidden activations) [B, H]
        logits, bias = out["logits"], out["bias"][-1]
        cl = out["active_actor"][0]  # [B, k] cliques
        sys_ok = (logits[-1].argmax(1) == y).float()
        ltm_ok = (logits[0].argmax(1) == y).float()
        contrib = h[:, :, None] * last.weight.T[None]          # [B, H, out]: each cell's contribution
        cell_norm = contrib.norm(dim=2)                          # [B, H]
        summed = contrib.sum(1)                                  # [B, out]
        biases[name] = bias
        cliques[name] = cl
        res[name] = {
            "acc_sys": float(sys_ok.mean()), "acc_ltm": float(ltm_ok.mean()),
            "flip": float((logits[-1].argmax(1) != logits[0].argmax(1)).float().mean()),
            "bias_abs": float(bias.abs().mean()), "gain_sat": float((torch.tanh(bias).abs() > 0.9).float().mean()),
            "trained_overlap": float(used[cl].float().sum(1).mean()),
            "out_bias_norm": float(last.bias.norm()), "cells_sum_norm": float(summed.norm(dim=1).mean()),
            "top_cell_share": float((cell_norm.max(1).values / cell_norm.sum(1).clamp_min(1e-9)).mean()),
        }
    def jac(a, b):
        A = torch.zeros(len(a), used.numel()).scatter_(1, a, 1.0)
        B = torch.zeros(len(b), used.numel()).scatter_(1, b, 1.0)
        inter = A @ B.T
        return float((inter / (2 * a.shape[1] - inter)).mean())
    res["J_old_new"] = jac(cliques["old"], cliques["new"])
    res["J_old_old"] = jac(cliques["old"], cliques["old"])
    mean_new = biases["new"].mean(0)
    for name in groups:
        res[name]["cos_new"] = float(torch.nn.functional.cosine_similarity(biases[name], mean_new[None]).mean())
    out_col = last.weight.norm(dim=0)            # per cell: outgoing weights (output layer columns)
    in_row = mlp.layers[0].weight.norm(dim=1)    # per cell: incoming weights (first layer rows)
    F = out_col.numel() // used.numel()
    out_cell, in_cell = out_col.view(-1, F).norm(dim=1), in_row.view(-1, F).norm(dim=1)
    for k, v in (("out_norm", out_cell), ("in_norm", in_cell)):
        res[k] = {"trained_mean": float(v[used].mean()) if used.any() else None,
                  "untrained_mean": float(v[~used].mean()), "trained_max": float(v[used].max()) if used.any() else None}
    hook.remove()
    json.dump(res, open(os.path.join(own.out, "probe.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
