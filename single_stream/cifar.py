"""
CIFAR-100 coarse-pair stream (single_stream_paper plan.md, "Next: CIFAR-100, then the preprint"; Dave 26 Nov 2026).

Binary classification between the two coarse classes of a pair (label 0 = side a, 1 = side b); samples arrive by fine
class (5 per coarse class). One run (pair, seed, cluster size c):
  pretrain     the first fine class of each side, `pretrain_epochs` epochs of the clustered stream (the LTM's
               pre-training; the STM variants are offline until it ends)
  intro 1-8    the other 8 fine classes one at a time, alternating sides (a, b, a, b, ...): each of the new class's
               training images once, mixed with clusters of the fine classes seen so far so that the new class is
               `share` (75%) of the exposures
  resilience   the first introduced fine class again, in the same way (the run's extension)
Every fine class's order within its side is drawn from the seed; the validation split (`val_per_class` of each fine
class's 500 training images) is fixed by `split_seed`, the same for every seed and model. The schedule (classes and
the exact sample order, as indices into CIFAR-100's training file) is saved with each run, and its hash goes into the
run's summary, so every model of a seed sees the same samples.
Paired (`paired=True`, Dave 27 Nov 2026; run_cifar --paired, from probe2): the 8 classes arrive as 4 pairs, one fine class
of each side (a_k, b_k), each phase only the pair's images, every one once, in alternating clusters of c (a, b, a,
...): the labels are 50/50 within a phase and the classes seen so far are always balanced across the sides, so
always answering one label scores 0.5 everywhere. The resilience extension re-presents the first pair.
Clustering: within a phase, the new class's images and the others' are cut into clusters of c samples of one fine
class and interleaved as ClusteredStream does (a group is not picked twice in a row while another remains). The
others' clusters come from seen fine classes in a random cyclic order, c samples each (the last cut to fit).
"""
import hashlib
import os
import pickle

import numpy as np
import torch

from single_stream.stream import ClusteredStream

FINE_PER_COARSE = 5
POINTS = (1, 2, 4, 8, 16, 32, 64)  # a new class's n-th exposure: the few-shot points (as the held-out digit)


def load_cifar100(root):
    """{'train': (x, fine, coarse), 'test': (...)}: x (N, 3072) float32 in [0, 1], channel-major as the files; plus
    'fine_names', 'coarse_names'."""
    out = {}
    for split in ("train", "test"):
        d = pickle.load(open(os.path.join(root, split), "rb"), encoding="latin1")
        out[split] = (torch.from_numpy(d["data"]).float() / 255.0, np.array(d["fine_labels"]),
                      np.array(d["coarse_labels"]))
    meta = pickle.load(open(os.path.join(root, "meta"), "rb"), encoding="latin1")
    out["fine_names"], out["coarse_names"] = meta["fine_label_names"], meta["coarse_label_names"]
    return out


def fine_of(coarse, fine, c):
    """The fine classes of coarse class c, ascending."""
    return sorted(set(fine[coarse == c].tolist()))


def validation_split(fine, per_class, split_seed=0):
    """(train, validation) indices into the training file: `per_class` validation images of every fine class."""
    rng = np.random.default_rng(split_seed)
    val = np.sort(np.concatenate([rng.choice(np.flatnonzero(fine == f), per_class, replace=False)
                                  for f in np.unique(fine)]))
    return np.setdiff1d(np.arange(len(fine)), val), val


def _phase(new_idx, by_class, seen, groups_of, c, share, rng):
    """One introduction: the new class's images once plus clusters of seen classes up to (1 - share) of the phase.
    by_class: {fine: its training indices}; seen: the classes the others come from (no image twice in a phase).
    Returns the sample order (indices into the training file)."""
    n_other = int(round(len(new_idx) * (1 - share) / share))
    pools = {f: list(rng.permutation(by_class[f])) for f in seen} if n_other > 0 else {}
    chosen, cycle = [], []
    while n_other > 0:
        if not cycle:
            cycle = list(rng.permutation(seen))
        f = int(cycle.pop(0))
        k = min(c, n_other, len(pools[f]))
        chosen.append(np.array(pools[f][:k], dtype=np.int64))
        del pools[f][:k]
        n_other -= k
    idx = np.concatenate([new_idx] + chosen) if chosen else np.asarray(new_idx)
    # ClusteredStream cuts each group into clusters of c and interleaves them; the others drawn from one class in two
    # visits of the cycle merge into one group, which it re-cuts into clusters of c
    epoch = ClusteredStream(groups_of[idx], c, rng).epoch()
    return idx[epoch.order]


def geometric_clusters(idx_by_class, mean, rng):
    """The sparse-reward task's phase order (Dave 1 Dec 2026): clusters of one fine class with geometric lengths
    (mean `mean`, at least 1), each cluster's class drawn in proportion to its images not yet shown (so the next
    cluster's label repeats about half the time and both classes run out together); every image once. idx_by_class:
    {fine: its indices, already in their shown order}. Returns (order, cluster id per sample)."""
    pools = {f: list(v) for f, v in idx_by_class.items()}
    order, ids, k = [], [], 0
    while any(pools.values()):
        fs = [f for f in pools if pools[f]]
        w = np.array([len(pools[f]) for f in fs], dtype=float)
        f = fs[int(rng.choice(len(fs), p=w / w.sum()))]
        n = min(int(rng.geometric(1.0 / mean)), len(pools[f]))
        order.extend(pools[f][:n])
        del pools[f][:n]
        ids.extend([k] * n)
        k += 1
    return np.array(order, dtype=np.int64), np.array(ids, dtype=np.int64)


def make_schedule(pair, fine, coarse, train_idx, seed, cluster_size, pretrain_epochs, share=0.75, paired=False,
                  first=None, cluster_mean=None):
    """The run's classes and sample order. fine, coarse: labels of the training file; train_idx: its training split.
    Returns a dict (JSON-able) with 'stream' (np.int64 indices into the training file) and 'phases'. Paired: a phase's
    'new' is the pair [a_k, b_k] and share is not used. first: (fine of side a, fine of side b) introduced first (Dave
    1 Dec 2026: the remap classes, whose transfer points at the wrong label, must be introduced, scored in the cut
    window and re-presented in the resilience phase); the other classes' order (pre-training included) from the seed.
    cluster_mean (paired only; the sparse-reward task): the pair phases use geometric_clusters with this mean instead
    of alternating clusters of c (the pre-training is unchanged); the result then has 'clusters', a cluster id per
    stream sample (-1 in the pre-training)."""
    if cluster_mean is not None and not paired:
        raise ValueError("cluster_mean needs paired introductions")
    rng = np.random.default_rng(seed)
    a, b = pair
    if first is None:
        order = {side: [int(f) for f in rng.permutation(fine_of(coarse, fine, c))] for side, c in (("a", a), ("b", b))}
    else:
        order = {}
        for side, c, f1 in (("a", a, first[0]), ("b", b, first[1])):
            fs = fine_of(coarse, fine, c)
            if f1 not in fs:
                raise ValueError(f"first-pair class {f1} is not a fine class of coarse class {c}")
            rest = [int(f) for f in rng.permutation([f for f in fs if f != f1])]
            order[side] = rest[:1] + [int(f1)] + rest[1:]
    pretrain = [order["a"][0], order["b"][0]]
    intros = [f for k in range(1, FINE_PER_COARSE) for f in (order["a"][k], order["b"][k])]
    by_class = {f: train_idx[fine[train_idx] == f] for f in pretrain + intros}

    stream, phases = [], []
    pre = np.concatenate([by_class[f] for f in pretrain])
    cs = ClusteredStream(fine[pre], cluster_size, rng)
    for _ in range(pretrain_epochs):
        stream.append(pre[cs.epoch().order])
    phases.append({"kind": "pretrain", "new": None, "start": 0, "length": int(sum(len(s) for s in stream))})
    seen = list(pretrain)
    if paired:
        pairs = [[order["a"][k], order["b"][k]] for k in range(1, FINE_PER_COARSE)]
        clusters = [np.full(sum(len(s) for s in stream), -1, dtype=np.int64)] if cluster_mean is not None else None
        n_clusters = 0
        for kind, pr in [("intro", pr) for pr in pairs] + [("resilience", pairs[0])]:
            start = int(sum(len(s) for s in stream))
            if cluster_mean is None:
                idx = np.concatenate([by_class[f] for f in pr])
                stream.append(idx[ClusteredStream(fine[idx], cluster_size, rng).epoch().order])
            else:
                seg, ids = geometric_clusters({f: rng.permutation(by_class[f]) for f in pr}, cluster_mean, rng)
                stream.append(seg)
                clusters.append(ids + n_clusters)
                n_clusters += int(ids.max()) + 1
            phases.append({"kind": kind, "new": [int(f) for f in pr], "start": start, "length": len(stream[-1])})
        stream = np.concatenate(stream).astype(np.int64)
        out = {"pair": [int(a), int(b)], "seed": int(seed), "cluster_size": int(cluster_size),
               "pretrain_epochs": int(pretrain_epochs), "paired": True, "order": order, "pretrain": pretrain,
               "introductions": intros, "pairs": pairs, "phases": phases, "stream": stream,
               "first": None if first is None else [int(f) for f in first]}
        if cluster_mean is not None:
            out["cluster_mean"] = float(cluster_mean)
            out["clusters"] = np.concatenate(clusters)
        return out
    for kind, f in [("intro", f) for f in intros] + [("resilience", intros[0])]:
        others = [g for g in seen if g != f]
        start = int(sum(len(s) for s in stream))
        stream.append(_phase(rng.permutation(by_class[f]), by_class, others, fine, cluster_size, share, rng))
        phases.append({"kind": kind, "new": int(f), "start": start, "length": len(stream[-1])})
        if f not in seen:
            seen.append(f)
    stream = np.concatenate(stream).astype(np.int64)
    return {"pair": [int(a), int(b)], "seed": int(seed), "cluster_size": int(cluster_size),
            "pretrain_epochs": int(pretrain_epochs), "share": float(share), "order": order, "pretrain": pretrain,
            "introductions": intros, "phases": phases, "stream": stream}


def stream_hash(stream):
    return hashlib.sha256(np.ascontiguousarray(stream, dtype=np.int64).tobytes()).hexdigest()


def label(coarse, pair):
    """Target: the index of the sample's coarse class in `pair` (2 classes: 0 for side a, 1 for side b; 3 for a
    triple, Dave 17 Dec 2026). Coarse classes outside `pair` must not occur."""
    pair = list(pair)
    if len(pair) == 2:
        return torch.from_numpy((np.asarray(coarse) == pair[1]).astype(np.int64))
    index = {int(c): i for i, c in enumerate(pair)}
    return torch.from_numpy(np.array([index[int(c)] for c in np.asarray(coarse)], dtype=np.int64))


def make_group_schedule(group, fine, coarse, train_idx, seed, pretrain_epochs, cluster_mean, first=None, intro_phases=2,
                        per_class=256):
    """The 3-way sparse-reward stream (Dave 17 Dec 2026; plan.md "Sparse reward, 3-way"): k coarse classes, labels
    their index in `group`. Pre-training on one fine class of each (pretrain_epochs epochs, clusters of geometric
    length as the phases); then `intro_phases` phases, each introducing one new fine class of each coarse class,
    every new class cut at `per_class` images (its first per_class in a seeded order), in geometric clusters of mean
    cluster_mean (geometric_clusters); then the resilience phase re-presents the first phase's classes, the same
    images, reshuffled. first: one fine class per coarse class, introduced in the first phase (the remap classes).
    Same keys as make_schedule's paired output ('pairs' holds each phase's group of new classes)."""
    rng = np.random.default_rng(seed)
    k = len(group)
    order = {}
    for i, c in enumerate(group):
        fs = fine_of(coarse, fine, c)
        if first is None:
            order[i] = [int(f) for f in rng.permutation(fs)]
        else:
            if first[i] not in fs:
                raise ValueError(f"first class {first[i]} is not a fine class of coarse class {c}")
            rest = [int(f) for f in rng.permutation([f for f in fs if f != first[i]])]
            order[i] = rest[:1] + [int(first[i])] + rest[1:]
    if intro_phases > FINE_PER_COARSE - 1:
        raise ValueError(f"at most {FINE_PER_COARSE - 1} introduction phases")
    pretrain = [order[i][0] for i in range(k)]
    groups = [[order[i][j] for i in range(k)] for j in range(1, intro_phases + 1)]
    intros = [f for g in groups for f in g]
    by_class = {f: train_idx[fine[train_idx] == f] for f in pretrain}
    for f in intros:
        idx = train_idx[fine[train_idx] == f]
        by_class[f] = idx[np.sort(rng.permutation(len(idx))[:per_class])]
    stream, phases, clusters, n_clusters = [], [], [], 0
    for _ in range(pretrain_epochs):
        seg, ids = geometric_clusters({f: rng.permutation(by_class[f]) for f in pretrain}, cluster_mean, rng)
        stream.append(seg)
    phases.append({"kind": "pretrain", "new": None, "start": 0, "length": int(sum(len(s) for s in stream))})
    clusters.append(np.full(phases[0]["length"], -1, dtype=np.int64))
    for kind, g in [("intro", g) for g in groups] + [("resilience", groups[0])]:
        start = int(sum(len(s) for s in stream))
        seg, ids = geometric_clusters({f: rng.permutation(by_class[f]) for f in g}, cluster_mean, rng)
        stream.append(seg)
        clusters.append(ids + n_clusters)
        n_clusters += int(ids.max()) + 1
        phases.append({"kind": kind, "new": [int(f) for f in g], "start": start, "length": len(seg)})
    return {"pair": [int(c) for c in group], "seed": int(seed), "cluster_size": 0, "pretrain_epochs": int(pretrain_epochs),
            "paired": True, "group": True, "order": {str(i): v for i, v in order.items()}, "pretrain": pretrain,
            "introductions": intros, "pairs": groups, "phases": phases, "stream": np.concatenate(stream).astype(np.int64),
            "first": None if first is None else [int(f) for f in first], "cluster_mean": float(cluster_mean),
            "per_class": int(per_class), "clusters": np.concatenate(clusters)}


def score(records, phases, points=POINTS):
    if phases and any(isinstance(ph["new"], list) for ph in phases):
        return score_paired(records, phases, points)
    return score_single(records, phases, points)


def _controls(new):
    """Each new class of a phase with its controls: the other new classes (a pair: the partner; Dave 17 Dec 2026: a
    triple: the mean over the other two). [(f, [g...])] as strings."""
    new = [str(f) for f in new]
    return [(f, [g for g in new if g != f]) for f in new]


def score_paired(records, phases, points=POINTS, every=64):
    """
    Paired introductions (records: n and mem are {fine: value} over the pair). For each class f of a pair, at its
    n-th exposure (the first checkpoint there) for n in points, with its partner g as the control (Dave 27 Nov 2026:
    a cluster is all one label, so a class scored alone mid-cluster rewards answering the current label):
      Memorisation    mean(mem[f], acc[g]);  Generalisation  mean(acc[f], acc[g]);  zero_shot: acc[f] at n = 0
      Protection      worst pooled accuracy on the classes seen before the phase over its checkpoints
      Retention       pooled accuracy on the seen classes and the pair at the phase's end; reported, not in Overall
      Resilience      Generalisation in the resilience phase
    Each averaged over n, the pair's two classes and the phases; Overall, Overall - worst, rescaled as score_single.
    Whole-phase variants (Dave 3 Dec 2026: under sparse reward, learning comes after the first 64 exposures, which the
    few-shot points never see): "Memorisation (whole phase)" and "Generalisation (whole phase)" average the same
    pair terms over the phase's regular checkpoints (every `every` phase exposures, and its last) instead of the
    points, for each class once it has been shown (n > 0); "Overall (whole phase)" is the mean of those two,
    Protection and Resilience (Resilience as before; reported alongside, not replacing, Overall).
    Breakdown by pair (Dave 3 Dec 2026: the remap pair is the headline; overall and pairs are presented separately):
    "by_phase" gives each intro phase's terms (standard and whole-phase Memorisation and Generalisation, Protection);
    "First pair" is the first intro phase (the remap pair when the run sets --first-pair; also the resilience pair),
    with its whole-phase Memorisation and Generalisation, Protection, the run's Resilience and their mean ("First pair:
    Overall (whole phase)"); "Other pairs" the same over the remaining intro phases (no Resilience).
    """
    def pooled(r, classes):
        return float(np.mean([r["acc"][str(f)] for f in classes])) if classes else float("nan")

    per = {"Memorisation": [], "Generalisation": [], "zero_shot": [], "Protection": [], "Retention": []}
    whole = {"Memorisation (whole phase)": [], "Generalisation (whole phase)": []}
    intro_index = []
    res = []
    for i, ph in enumerate(phases):
        rs = [r for r in records if r["phase"] == i]
        if ph["kind"] == "pretrain" or not rs:
            continue
        regular = [r for r in rs if r.get("t_phase") is None or (r["t_phase"] > 0 and r["t_phase"] % every == 0)]
        if rs[-1] not in regular:
            regular.append(rs[-1])
        wm, wg = [], []
        for f, gs in _controls(ph["new"]):
            for r in regular:
                if r["n"][f] > 0 and r["mem"][f] is not None:
                    ag = float(np.mean([r["acc"][g] for g in gs]))
                    wm.append(0.5 * (r["mem"][f] + ag))
                    wg.append(0.5 * (r["acc"][f] + ag))
        if ph["kind"] != "resilience":
            whole["Memorisation (whole phase)"].append(np.mean(wm) if wm else np.nan)
            whole["Generalisation (whole phase)"].append(np.mean(wg) if wg else np.nan)
            intro_index.append(i)
        mem, gen, zero = [], [], []
        for f, gs in _controls(ph["new"]):
            at = {}
            for r in rs:
                at.setdefault(r["n"][f], r)
            for n in points:
                if n in at:
                    ag = float(np.mean([at[n]["acc"][g] for g in gs]))
                    mem.append(0.5 * (at[n]["mem"][f] + ag))
                    gen.append(0.5 * (at[n]["acc"][f] + ag))
            zero.append(rs[0]["acc"][f])
        if ph["kind"] == "resilience":
            res.append(np.mean(gen))
            continue
        others = [c for c in rs[0]["seen"] if c not in ph["new"]]
        per["Memorisation"].append(np.mean(mem))
        per["Generalisation"].append(np.mean(gen))
        per["zero_shot"].append(np.mean(zero))
        per["Protection"].append(min(pooled(r, others) for r in rs))
        per["Retention"].append(pooled(rs[-1], others + list(ph["new"])))
    out = _summarise(per, res)
    for k, v in whole.items():
        out[k] = float(np.nanmean(v)) if v else float("nan")
    parts = [out["Memorisation (whole phase)"], out["Generalisation (whole phase)"], out["Protection"],
             out["Resilience"]]
    parts = [x for x in parts if not np.isnan(x)]
    out["Overall (whole phase)"] = float(np.mean(parts)) if parts else float("nan")
    keys = ("Memorisation", "Generalisation", "Protection")
    by = {}
    for j, i in enumerate(intro_index):
        by[str(i)] = {k: float(per[k][j]) for k in keys}
        by[str(i)].update({k: float(whole[k][j]) for k in whole})
    out["by_phase"] = by
    first = by[str(intro_index[0])] if intro_index else None
    if first is not None:
        fp = {"Memorisation (whole phase)": first["Memorisation (whole phase)"],
              "Generalisation (whole phase)": first["Generalisation (whole phase)"],
              "Protection": first["Protection"], "Resilience": out["Resilience"]}
        vals = [v for v in fp.values() if not np.isnan(v)]
        fp["Overall (whole phase)"] = float(np.mean(vals)) if vals else float("nan")
        fp.update({"Memorisation": first["Memorisation"], "Generalisation": first["Generalisation"]})
        out["First pair"] = fp
        rest = [by[str(i)] for i in intro_index[1:]]
        if rest:
            op = {k: float(np.nanmean([r[k] for r in rest])) for k in rest[0]}
            op["Overall (whole phase)"] = float(np.nanmean([op["Memorisation (whole phase)"],
                                                            op["Generalisation (whole phase)"], op["Protection"]]))
            out["Other pairs"] = op
    return out


def score_single(records, phases, points=POINTS):
    """
    The metrics from a run's eval records (run_cifar.py, one per checkpoint: phase index, kind, new class, n = the new
    class's exposures so far in the phase, acc = {fine: accuracy on its evaluation images}, mem = accuracy on the new
    class's training images shown so far, seen = the fine classes seen before the phase).
      Memorisation    mean over the introductions of the mean over n in points of mem
      Generalisation  ... of acc[new]; zero_shot: acc[new] at n = 0 (logged; Dave 27 Nov 2026: no gain)
      Protection      mean over the introductions of the worst pooled accuracy on the seen classes (excluding the
                      new one) over the introduction's checkpoints
      Retention       mean over the introductions of the pooled accuracy on the seen classes and the new one at the
                      introduction's end
      Resilience      mean over n in points of acc[new] in the resilience phase
    Overall = the mean of the core four (of those present: _summarise); Overall - worst = their minimum. Pooled =
    equal weight per class.
    """
    def pooled(r, classes):
        return float(np.mean([r["acc"][str(f)] for f in classes])) if classes else float("nan")

    per = {"Memorisation": [], "Generalisation": [], "zero_shot": [], "Protection": [], "Retention": []}
    res = []
    for i, ph in enumerate(phases):
        rs = [r for r in records if r["phase"] == i]
        if ph["kind"] == "pretrain" or not rs:
            continue
        at = {}
        for r in rs:  # the first checkpoint at each n: the one right after the n-th exposure (n stays put while
            at.setdefault(r["n"], r)  # other classes' clusters are shown)
        f = str(ph["new"])
        gen = [at[n]["acc"][f] for n in points if n in at]
        if ph["kind"] == "resilience":
            res.append(np.mean(gen))
            continue
        per["Memorisation"].append(np.mean([at[n]["mem"] for n in points if n in at]))
        per["Generalisation"].append(np.mean(gen))
        per["zero_shot"].append(at[0]["acc"][f] if 0 in at else float("nan"))
        others = [g for g in rs[0]["seen"] if g != ph["new"]]
        per["Protection"].append(min(pooled(r, others) for r in rs))
        per["Retention"].append(pooled(rs[-1], others + [ph["new"]]))
    return _summarise(per, res)


def _summarise(per, res):
    """Overall and Overall - worst over the core metrics the run has: Memorisation, Generalisation, Protection and
    Resilience. Retention is reported but not in Overall (Dave 1 Dec 2026: Resilience replaces it; the world is a
    series of adaptations to local conditions, so late plasticity counts and end-of-phase recall after sleep barely
    separates the models). A stream cut before the resilience phase (--max-exposures; Dave 27 Nov 2026: the RL STM's
    tuning probes skip it) has no Resilience, and its Overall is the mean of the other three ("core" lists the
    metrics used)."""
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in per.items()}
    out["Resilience"] = float(np.mean(res)) if res else float("nan")
    names = [k for k in ("Memorisation", "Generalisation", "Protection", "Resilience") if not np.isnan(out[k])]
    core = [out[k] for k in names]
    out["core"] = names
    out["Overall"] = float(np.mean(core)) if core else float("nan")
    out["Overall - worst"] = float(np.min(core)) if core else float("nan")
    out["rescaled"] = {k: 2 * out[k] - 1 for k in ("Memorisation", "Generalisation", "Protection", "Retention",
                                                    "Resilience", "Overall", "Overall - worst")}
    return out



def _cold(group, rewarded):
    """Cold steps: within each run of equal `group` values, the steps up to and including the first rewarded one."""
    cold = np.zeros(len(group), dtype=bool)
    seen = False
    for i in range(len(group)):
        if i == 0 or group[i] != group[i - 1]:
            seen = False
        cold[i] = not seen
        seen = seen or bool(rewarded[i])
    return cold


def reward_task_metrics(steps, phases):
    """
    The sparse-reward task's stream metrics (Dave 1 Dec 2026), per phase and averaged over the intro phases. steps:
    {t, y, action, reward, draw, cluster} arrays over the reward-task samples (t = stream position; draw = whether a
    right answer there is rewarded). A cluster's cold steps are those up to and including its first rewarded step
    (the agent answers before the reward arrives); the rest are warm. Clusters are the generated ones (two in a row
    of the same fine class look like one to the agent); label runs (maximal runs of one label) are scored the same way.
      reward_rate   rewards per step
      acc           right answers (rewarded or not)
      cold_acc      acc on cold steps: the headline, labelling a new cluster before any reward
      warm_acc      acc on warm steps
      cold_run_acc  cold_acc over label runs
      history_acc   reference: an image-blind agent that repeats the last label revealed to it, where the label is
                    revealed at every step whose draw allows it, right or wrong (as a +-1 reward would). Under +1-only
                    reward it is an upper bound for history alone (plan.md: 1 - .5 / (1 + p(m - 1)) for long phases)
    """
    t, y, a, r, d, c = (np.asarray(steps[k]) for k in ("t", "y", "action", "reward", "draw", "cluster"))
    keys = ("reward_rate", "penalty_rate", "acc", "cold_acc", "warm_acc", "cold_frac", "cold_run_acc", "history_acc")
    f = lambda v: float(np.mean(v)) if len(v) else float("nan")
    out = {}
    for i, ph in enumerate(phases):
        if ph["kind"] == "pretrain":
            continue
        m = (t >= ph["start"]) & (t < ph["start"] + ph["length"])
        if not m.any():
            continue
        yy, aa, rr, dd, cc = y[m], a[m], r[m], d[m], c[m]
        right = aa == yy
        runs = np.concatenate([[0], np.cumsum(yy[1:] != yy[:-1])])
        pos = (rr > 0).astype(rr.dtype)  # -1 (a penalty, Dave 17 Dec 2026) is not a reward here
        cold, cold_run = _cold(cc, pos), _cold(runs, pos)
        last, hist = -1, []
        for k in range(len(yy)):
            hist.append(last == yy[k] if last >= 0 else 0.5)
            if dd[k]:
                last = int(yy[k])
        out[str(i)] = {"kind": ph["kind"], "steps": int(m.sum()), "reward_rate": f(rr > 0), "penalty_rate": f(rr < 0), "acc": f(right),
                       "cold_acc": f(right[cold]), "warm_acc": f(right[~cold]), "cold_frac": f(cold),
                       "cold_run_acc": f(right[cold_run]), "history_acc": f(np.array(hist, dtype=float))}
    intro = [v for v in out.values() if v["kind"] == "intro"]
    out["intro_mean"] = {k: float(np.nanmean([v[k] for v in intro])) for k in keys} if intro else {}
    return out
