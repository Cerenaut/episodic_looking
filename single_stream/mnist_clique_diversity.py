"""
Clique diversity of the RL STM's address on MNIST (Dave 5 Dec 2026: do the MNIST RL-STM results, made with the
LTM-feature address, need revisiting after the CIFAR finding that a binary LTM's features collapse by predicted label?).

Loads a run_tasks LTM snapshot (--snapshot-before), builds the STM of a run's args (its address as run: the first
observation [LTM features, zero bias, LTM logits], conditioning as the run), and for comparison the token address
(--stm-key-source tokens, whitened with λ in --lambdas, fitted on --fit images of the task's training set). For the
evaluation images of the snapshot's task (--per-class per class): cells used, top cell share, Jaccard overlap within
a class, between classes, and between classes split by whether the LTM predicts the same class (as
clique_diversity.py on CIFAR).

    PYTHONPATH=. python -m single_stream.mnist_clique_diversity --snapshot <snapshot_task*.pt> --run-args <args.json> \
        --out <dir>
"""
import argparse
import copy
import json
import os

import numpy as np
import torch

from single_stream import datasets, tasks
from single_stream.clique_diversity import jaccard
from single_stream.preprocessor import load_checkpoint
from single_stream.run_stream import build_stm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", required=True)
    p.add_argument("--run-args", required=True, help="args.json of an RL-STM run (its STM settings)")
    p.add_argument("--out", required=True)
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--fit", type=int, default=2000)
    p.add_argument("--lambdas", default="1,100")
    own = p.parse_args()
    os.makedirs(own.out, exist_ok=True)
    from single_stream.run_stream import build_parser
    defaults = {a.dest: a.default for a in build_parser("")._actions if a.dest != "help"}  # flags newer than the run
    args = argparse.Namespace(**{**defaults, **json.load(open(own.run_args))})
    torch.manual_seed(0)
    snap = torch.load(own.snapshot, weights_only=False)
    ltm = snap["model"].ltm if hasattr(snap["model"], "ltm") else snap["model"]
    net = ltm.net
    name = snap["task_name"]
    train_raw, eval_raw = datasets.load(args.dataset, args.data_root, args.val_holdout, args.split_seed)
    pre = load_checkpoint(args.preproc)
    pre.tag = os.path.basename(os.path.dirname(os.path.abspath(args.preproc)))
    cache = args.feature_cache or None
    ev = tasks.featurized(name, eval_raw, pre, cache)
    tr = tasks.featurized(name, train_raw, pre, cache)
    rng = np.random.default_rng(0)
    y_all = ev.y.numpy()
    idx = np.concatenate([rng.choice(np.flatnonzero(y_all == c), own.per_class, replace=False) for c in np.unique(y_all)])
    x, y = ev.x[idx], y_all[idx]
    x_fit = tr.x[rng.choice(len(tr), min(own.fit, len(tr)), replace=False)]
    C = int(net.head.out_features) if hasattr(net, "head") else 10

    def score(label, cl, pred):
        J = jaccard(cl, cl)
        same = torch.from_numpy(y[:, None] == y[None, :])
        off = ~torch.eye(len(y), dtype=torch.bool)
        sp = torch.from_numpy(pred[:, None] == pred[None, :])
        H = int(cl.max()) + 1
        counts = torch.bincount(cl.flatten(), minlength=H)
        rec = {"address": label, "cells_used": float((counts > 0).float().sum()) / args.stm_hidden,
               "top_share": float(counts.max()) / len(y), "J_within": float(J[same & off].mean()),
               "J_between": float(J[~same].mean()), "J_between_samepred": float(J[~same & sp].mean()),
               "J_between_diffpred": float(J[~same & ~sp].mean())}
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
        return rec

    results = []
    stm = build_stm(args, net, C)
    with torch.no_grad():
        out = stm._ltm(x, None)
        pred = out["logits"].argmax(1).numpy()
        obs = stm.observation(out, torch.zeros(len(x), stm.model.bias_size))
        m = stm.model
        if m.input_conditioner_first.uses_statistics():
            o_fit = stm.observation(stm._ltm(x_fit, None), torch.zeros(len(x_fit), m.bias_size))
            while not m.input_conditioner_first.is_frozen():
                m.input_conditioner_first.update(o_fit)
        key = m.input_conditioner_first(obs) * m.mask_key_weight
        results.append(score(f"as run (features, conditioning {args.stm_conditioning})", m.model_actor.encode(key), pred))
        results[-1]["ltm_acc"] = float((pred == y).mean())
    for lam in [float(v) for v in own.lambdas.split(",")]:
        a = copy.copy(args)
        a.stm_key_source, a.stm_conditioning, a.stm_whiten_lambda = "tokens", "whiten", lam
        stm_t = build_stm(a, net, C)
        with torch.no_grad():
            stm_t.model.token_conditioner.fit(stm_t.token_key(x_fit))
            cl = stm_t.model.token_cliques(stm_t.token_key(x))[0]
        results.append(score(f"tokens, whiten {lam:g}", cl, pred))
    json.dump({"snapshot": own.snapshot, "task": name, "results": results},
              open(os.path.join(own.out, "mnist_clique_diversity.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
