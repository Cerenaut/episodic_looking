"""
Clique diversity of the RL STM's sparse address (Dave 3 Dec 2026, stage 0 of the sparsity/conditioning sweep).

Pre-trains the LTM once on a run's stream (its pre-training phase, as run_cifar: dense labels, the STM offline),
then, for each STM shape (hidden cells H, clique size k) and input conditioning, computes the clique the STM's actor
encoder gives each evaluation image: the key is the thinking episode's first observation ([LTM features, zero bias,
LTM logits]), conditioned, times the mask-key weights, as MnistModel.prepare_input. Conditioning statistics
(centre, centre-scale) come from the pre-training classes' training images (the STM's burn-in, idealised: a fresh
STM sees far fewer distinct images before its statistics freeze). No STM learning: the address alone.

Per setting:
  cells_used     fraction of the H cells in at least one clique
  top_share      fraction of images whose clique contains the most used cell
  J_within       mean Jaccard overlap of two images of the same fine class
  J_pair         ... one image of each of the remap pair (the first introduced pair)
  J_new_old      ... a remap-pair image and a pre-training-class image
  J_all          ... two images of different fine classes, over all 10

    PYTHONPATH=. python -m single_stream.clique_diversity --out <dir> <run_cifar args of the base run, without --out>
"""
import argparse
import copy
import itertools
import json
import os
import sys

import numpy as np
import torch

from single_stream import cifar
from single_stream.preprocessor import featurize, load_checkpoint
from single_stream.run_cifar import parse_args
from single_stream.run_stream import build_model, build_stm
from single_stream.datasets import StreamDataset


def jaccard(a, b):
    """Mean Jaccard overlap over all pairs of rows of a [n, k] and b [m, k] index sets (cells), as one matrix op."""
    H = int(max(a.max(), b.max())) + 1
    A = torch.zeros(len(a), H).scatter_(1, a, 1.0)
    B = torch.zeros(len(b), H).scatter_(1, b, 1.0)
    inter = A @ B.T
    k = a.shape[1]
    return inter / (2 * k - inter)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--hidden", default="1000,2000,4000")
    p.add_argument("--k", default="16,24,32")
    p.add_argument("--conditioning", default="none,centre,centre-scale,layernorm")
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--whiten-lambdas", default="0.1", help="for --conditioning whiten: shrinkage values")
    p.add_argument("--logit-weights", default="1", help="mask-key weight(s) of the logits part (MnistModel default 1)")
    p.add_argument("--alt-keys", default="", help="also score alternative key sources with the same encoder shape: "
                   "ltm_whiten (LTM features, PCA-whitened on the pre-training images), tokens_mean (the frozen "
                   "preprocessor tokens averaged over positions), tokens_flat (all tokens); centred on pre-training")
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
    train = StreamDataset(x_tr, y_tr, fine[rows], 2, "train")
    model = build_model(args, train, (pre.num_tokens, pre.channels))
    for idx in stream[:pre_len]:  # the dense pre-training, as run_cifar (STM offline)
        r = row_of[int(idx)]
        model.observe(x_tr[r:r + 1], y_tr[r:r + 1])
    net = model.ltm.net

    rng = np.random.default_rng(0)
    ev = np.concatenate([rng.choice(va[fine[va] == f], own.per_class, replace=False) for f in classes])
    x_ev, f_ev = featurize(pre, x_file[ev]), fine[ev]
    pre_rows = np.flatnonzero(np.isin(fine[rows], sched["pretrain"]))
    remap = sched["phases"][1]["new"]

    def first_obs(stm, x):
        out = stm._ltm(x, None)
        return stm.observation(out, torch.zeros(len(x), stm.model.bias_size))

    results = []
    conds = [(c, float(l)) for c in own.conditioning.split(",") if c for l in
             (own.whiten_lambdas.split(",") if c == "whiten" else ["nan"])]
    for H, k, (cond, wl), lw in itertools.product([int(v) for v in own.hidden.split(",")],
                                                  [int(v) for v in own.k.split(",")], conds,
                                                  [float(v) for v in own.logit_weights.split(",")]):
        a = copy.copy(args)
        a.stm_hidden, a.stm_sparsity, a.stm_conditioning = H, k, cond
        a.stm_whiten_lambda = wl if cond == "whiten" else 0.1
        torch.manual_seed(args.seed)
        stm = build_stm(a, net, 2)
        m = stm.model
        with torch.no_grad():
            if cond == "whiten":  # as CLSModel.fit_key_conditioning, on the pre-training classes (the buffer's)
                m.input_conditioner_first.fit(first_obs(stm, x_tr[pre_rows]))
            elif m.input_conditioner_first.uses_statistics():
                obs = first_obs(stm, x_tr[pre_rows])
                while not m.input_conditioner_first.is_frozen():
                    m.input_conditioner_first.update(obs)
            w = m.mask_key_weight.clone()
            w[m.encoded_size + m.bias_size:] = lw
            obs_ev = first_obs(stm, x_ev)
            key = m.input_conditioner_first(obs_ev) * w
            pred = obs_ev[:, -2:].argmax(1).numpy()  # the LTM's predicted label
            cl = m.model_actor.encode(key)
        J = jaccard(cl, cl)
        same = torch.from_numpy(f_ev[:, None] == f_ev[None, :])
        off = ~torch.eye(len(f_ev), dtype=torch.bool)
        mask = lambda fa, fb: torch.from_numpy(np.isin(f_ev, fa)[:, None] & np.isin(f_ev, fb)[None, :])
        counts = torch.bincount(cl.flatten(), minlength=H)
        sp = torch.from_numpy(pred[:, None] == pred[None, :])
        rec = {"H": H, "k": k, "density": k / H, "conditioning": cond, "whiten_lambda": wl, "logit_w": lw,
               "cells_used": float((counts > 0).float().mean()),
               "top_share": float(counts.max()) / len(f_ev),
               "J_within": float(J[same & off].mean()),
               "J_pair": float(J[mask([remap[0]], [remap[1]])].mean()),
               "J_new_old": float(J[mask(remap, sched["pretrain"])].mean()),
               "J_all": float(J[~same].mean()),
               "J_diffclass_samepred": float(J[~same & sp].mean()), "J_diffclass_diffpred": float(J[~same & ~sp].mean()),
               "key_norm_features": float(key[:, :m.encoded_size].norm(dim=1).mean()),
               "key_norm_logits": float(key[:, m.encoded_size + m.bias_size:].norm(dim=1).mean())}
        results.append(rec)
        print(" ".join(f"{k_}={v:.3f}" if isinstance(v, float) else f"{k_}={v}" for k_, v in rec.items()), flush=True)
    if own.alt_keys:
        from model.sparse.sparse_distributed_encoder import SparseDistributedEncoder
        stm0 = build_stm(args, net, 2)
        with torch.no_grad():
            f_pre = stm0._ltm(x_tr[pre_rows], None)["features"]
            f_ev_ = stm0._ltm(x_ev, None)["features"]
            pred = stm0._ltm(x_ev, None)["logits"].argmax(1).numpy()
        C = pre.channels
        sources = {}
        for name in own.alt_keys.split(","):
            if name == "ltm_whiten":
                mu = f_pre.mean(0)
                u, sv, vt = torch.linalg.svd(f_pre - mu, full_matrices=False)
                W = vt.T / (sv / np.sqrt(len(f_pre)) + 1e-3)
                sources[name] = ((f_pre - mu) @ W, (f_ev_ - mu) @ W)
            elif name == "tokens_mean":
                g = lambda x: x.reshape(len(x), -1, C).mean(1)
                sources[name] = (g(x_tr[pre_rows]), g(x_ev))
            elif name == "tokens_flat":
                sources[name] = (x_tr[pre_rows], x_ev)
            else:
                raise ValueError(name)
        for (name, (kp, ke)), H, k in itertools.product(sources.items(), [int(v) for v in own.hidden.split(",")],
                                                         [int(v) for v in own.k.split(",")]):
            key = ke - kp.mean(0)
            enc = SparseDistributedEncoder(input_key_size=key.shape[1], memory_size=H, sparsity=k,
                                           device=torch.device("cpu"), seed=args.seed)
            with torch.no_grad():
                cl = enc.encode(key)
            J = jaccard(cl, cl)
            same = torch.from_numpy(f_ev[:, None] == f_ev[None, :])
            off = ~torch.eye(len(f_ev), dtype=torch.bool)
            mask = lambda fa, fb: torch.from_numpy(np.isin(f_ev, fa)[:, None] & np.isin(f_ev, fb)[None, :])
            sp = torch.from_numpy(pred[:, None] == pred[None, :])
            counts = torch.bincount(cl.flatten(), minlength=H)
            rec = {"key": name, "H": H, "k": k, "cells_used": float((counts > 0).float().mean()),
                   "top_share": float(counts.max()) / len(f_ev), "J_within": float(J[same & off].mean()),
                   "J_pair": float(J[mask([remap[0]], [remap[1]])].mean()),
                   "J_new_old": float(J[mask(remap, sched["pretrain"])].mean()), "J_all": float(J[~same].mean()),
                   "J_diffclass_samepred": float(J[~same & sp].mean()),
                   "J_diffclass_diffpred": float(J[~same & ~sp].mean())}
            results.append(rec)
            print(" ".join(f"{k_}={v:.3f}" if isinstance(v, float) else f"{k_}={v}" for k_, v in rec.items()), flush=True)
    json.dump({"argv": sys.argv[1:], "results": results}, open(os.path.join(own.out, "clique_diversity.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
