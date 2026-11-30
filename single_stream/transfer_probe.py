"""
CIFAR-100 transfer to an unseen fine class, per coarse pair (Dave 30 Nov 2026: the development pair may have more
transfer than the evaluation pairs; a new fine class's zero-shot accuracy then carries most of the few-shot score).
Frozen preprocessor features, the binary linear probe of select_pairs.py, training split only (the test set is never
touched). For each fine class h of the pair: the probe trained on k sibling fine classes per side (h excluded),
accuracy on h's validation images = transfer; k = 4 (all the others) and k = 1 (as the stream's first pair, which has
seen one sibling per side; mean over --draws random sibling choices). Reference: the probe trained on all 10 (h
included), accuracy on h's validation images.

    python -m single_stream.transfer_probe --preproc runs_ss/preproc/tinyimagenet_conv_c32_s0/preproc.pt \
        --out runs_ss/cifar/transfer_probe [--pairs 3,7 2,18 10,19 0,1 | --all]
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch

from single_stream import cifar
from single_stream.preprocessor import featurize, load_checkpoint
from single_stream.select_pairs import probe


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preproc", required=True)
    p.add_argument("--cifar-root", default=os.path.expanduser("~/dev/claude/cifar-100-python"))
    p.add_argument("--val-per-class", type=int, default=100)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--pairs", nargs="*", default=["3,7", "2,18", "10,19", "0,1"],
                   help="development, easy, medium, hard (plan.md, 26 Nov)")
    p.add_argument("--all", action="store_true", help="every coarse pair (190)")
    p.add_argument("--draws", type=int, default=4, help="random sibling choices for k = 1")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    d = cifar.load_cifar100(args.cifar_root)
    x, fine, coarse = d["train"]
    tr, va = cifar.validation_split(fine, args.val_per_class, args.split_seed)
    feats = featurize(load_checkpoint(args.preproc), x)
    pairs = list(itertools.combinations(range(20), 2)) if args.all else [tuple(map(int, s.split(","))) for s in args.pairs]
    rows = []
    for a, b in pairs:
        sides = {c: cifar.fine_of(coarse, fine, c) for c in (a, b)}

        def acc(train_fine, h):
            mtr = tr[np.isin(fine[tr], train_fine)]
            mva = va[fine[va] == h]
            return probe(feats[mtr], cifar.label(coarse[mtr], (a, b)), feats[mva], cifar.label(coarse[mva], (a, b)))

        per = []
        for side, other in ((a, b), (b, a)):
            for h in sides[side]:
                sib, opp = [f for f in sides[side] if f != h], sides[other]
                ref = acc(sides[a] + sides[b], h)
                k4 = acc(sib + opp, h)
                k1 = float(np.mean([acc([int(rng.choice(sib)), int(rng.choice(opp))], h) for _ in range(args.draws)]))
                per.append({"fine": int(h), "name": d["fine_names"][h], "coarse": int(side), "ref": ref, "k4": k4, "k1": k1})
        m = {k: float(np.mean([r[k] for r in per])) for k in ("ref", "k4", "k1")}
        worst = min(per, key=lambda r: r["k4"])
        rows.append({"pair": [a, b], "names": [d["coarse_names"][a], d["coarse_names"][b]], **m,
                     "worst_k4": worst, "per_fine": per})
        print(f"{a:2d},{b:2d}  ref {m['ref']:.3f}  k4 {m['k4']:.3f}  k1 {m['k1']:.3f}  worst k4 {worst['name']} "
              f"{worst['k4']:.2f}  {d['coarse_names'][a]} vs {d['coarse_names'][b]}", flush=True)
    json.dump({"args": vars(args), "pairs": rows}, open(os.path.join(args.out, "transfer.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
