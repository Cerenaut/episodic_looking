"""
Choosing triples for the 3-way sparse-reward task (Dave 17 Dec 2026): transfer to an unseen fine class within a triple
of coarse classes, as transfer_probe.py does for pairs. Frozen preprocessor features, a multinomial linear probe,
training split only (the test set is never touched). For each fine class h of a triple:
  ref   the probe trained on all 15 fine classes (h included), accuracy on h's validation images (learnable)
  k1    the probe trained on one sibling per coarse class (h's side: a sibling of h; mean over --draws choices), as the
        stream's first introduction has seen; accuracy on h (transfer; below 1/3 = pointing at a wrong class)
Candidates: each base pair (--bases) extended by every third coarse class. Per triple, the first group is the fine
class with the lowest k1 in each coarse class (the remap classes); scores: their mean k1 and the triple's mean ref.

    python -m single_stream.triple_probe --preproc runs_ss/preproc/tinyimagenet_conv_c32_s0/preproc.pt --out <dir>
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from single_stream import cifar
from single_stream.preprocessor import featurize, load_checkpoint


def probe(x_tr, y_tr, x_va, y_va, k, l2=1e-3, steps=100):
    """Multinomial logistic regression on standardised features; validation accuracy."""
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    a, b = (x_tr - mu) / sd, (x_va - mu) / sd
    w = torch.zeros(a.shape[1], k, requires_grad=True)
    c = torch.zeros(k, requires_grad=True)
    opt = torch.optim.LBFGS([w, c], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(a @ w + c, y_tr) + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return float(((b @ w + c).argmax(1) == y_va).float().mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preproc", required=True)
    p.add_argument("--cifar-root", default="data/cifar-100-python")
    p.add_argument("--val-per-class", type=int, default=100)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--bases", nargs="*", default=["10,19", "1,5", "4,12"], help="pairs to extend by a third class")
    p.add_argument("--exclude", default="", help="coarse classes never used as the third class (comma list)")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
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
    rows = []
    for base in args.bases:
        a, b = map(int, base.split(","))
        for c in range(20):
            if c in (a, b) or c in {int(v) for v in args.exclude.split(",") if v}:
                continue
            group = (a, b, c)
            sides = {g: cifar.fine_of(coarse, fine, g) for g in group}

            def acc(train_fine, h):
                mtr = tr[np.isin(fine[tr], train_fine)]
                mva = va[fine[va] == h]
                return probe(feats[mtr], cifar.label(coarse[mtr], group), feats[mva], cifar.label(coarse[mva], group), 3)

            every = [f for g in group for f in sides[g]]
            per = []
            for g in group:
                for h in sides[g]:
                    sib = [f for f in sides[g] if f != h]
                    others = [sides[o] for o in group if o != g]
                    ref = acc(every, h)
                    k1 = float(np.mean([acc([int(rng.choice(sib))] + [int(rng.choice(o)) for o in others], h)
                                        for _ in range(args.draws)]))
                    per.append({"fine": int(h), "name": d["fine_names"][h], "coarse": int(g), "ref": ref, "k1": k1})
            first = [min([r for r in per if r["coarse"] == g], key=lambda r: r["k1"]) for g in group]
            row = {"group": list(group), "names": [d["coarse_names"][g] for g in group],
                   "ref": float(np.mean([r["ref"] for r in per])), "first": [r["fine"] for r in first],
                   "first_names": [r["name"] for r in first], "first_k1": float(np.mean([r["k1"] for r in first])),
                   "first_ref": float(np.mean([r["ref"] for r in first])), "per_fine": per}
            rows.append(row)
            print(f"{a:2d},{b:2d},{c:2d}  ref {row['ref']:.3f}  first k1 {row['first_k1']:.3f} (ref {row['first_ref']:.2f})  "
                  f"{', '.join(row['first_names'])}  {' / '.join(row['names'])}", flush=True)
            json.dump({"args": vars(args), "triples": rows}, open(os.path.join(args.out, "triples.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
