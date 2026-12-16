import unittest

import numpy as np

from single_stream import cifar


def fake_cifar(per_class=500):
    """Labels shaped like CIFAR-100's training file: 20 coarse classes of 5 fine classes each."""
    coarse_of = np.repeat(np.arange(20), 5)
    rng = np.random.default_rng(0)
    perm = rng.permutation(100)           # fine ids not contiguous within a coarse class, as in CIFAR-100
    fine = np.repeat(perm, per_class)
    coarse = coarse_of[np.argsort(perm)][fine]
    return fine, coarse


class TestSchedule(unittest.TestCase):

    def setUp(self):
        self.fine, self.coarse = fake_cifar()
        self.train, self.val = cifar.validation_split(self.fine, 100)

    def make(self, seed=0, c=64, epochs=2):
        return cifar.make_schedule((3, 7), self.fine, self.coarse, self.train, seed, c, epochs)

    def test_classes_and_phases(self):
        s = self.make()
        a, b = cifar.fine_of(self.coarse, self.fine, 3), cifar.fine_of(self.coarse, self.fine, 7)
        self.assertEqual(sorted(s["order"]["a"]), a)
        self.assertEqual(sorted(s["order"]["b"]), b)
        self.assertEqual(s["pretrain"], [s["order"]["a"][0], s["order"]["b"][0]])
        intros = s["introductions"]
        self.assertEqual(len(intros), 8)
        self.assertTrue(all(f in a for f in intros[0::2]) and all(f in b for f in intros[1::2]))  # alternating sides
        kinds = [p["kind"] for p in s["phases"]]
        self.assertEqual(kinds, ["pretrain"] + ["intro"] * 8 + ["resilience"])
        self.assertEqual(s["phases"][-1]["new"], intros[0])
        self.assertEqual(sum(p["length"] for p in s["phases"]), len(s["stream"]))

    def test_phase_contents(self):
        for c in (32, 64, 256):
            s = self.make(c=c)
            stream = s["stream"]
            self.assertFalse(np.isin(stream, self.val).any())        # never a validation image
            pre = s["phases"][0]
            seg = stream[pre["start"]:pre["start"] + pre["length"]]
            self.assertEqual(set(self.fine[seg]), set(s["pretrain"]))
            self.assertEqual(len(seg), 2 * 800)                      # 2 epochs of 2 classes x 400 images
            seen = set(s["pretrain"])
            for ph in s["phases"][1:]:
                seg = stream[ph["start"]:ph["start"] + ph["length"]]
                new = self.fine[seg] == ph["new"]
                self.assertEqual(new.sum(), 400)                     # every training image of the new class once
                self.assertEqual(len(set(seg[new])), 400)
                self.assertAlmostEqual(new.mean(), 0.75, places=2)
                self.assertEqual(len(set(seg)), len(seg))            # no image twice in a phase
                self.assertTrue(set(self.fine[seg[~new]]) <= seen - {ph["new"]})
                seen.add(ph["new"])

    def test_others_interleaved(self):
        from single_stream.stream import run_lengths
        s = self.make(c=32)
        for ph in s["phases"][1:]:
            seg = s["stream"][ph["start"]:ph["start"] + ph["length"]]
            others = self.fine[seg] != ph["new"]
            # the other classes' clusters are interleaved with the new class's, not all in one block
            runs = run_lengths(np.where(others, self.fine[seg], -1))
            self.assertGreater(len(runs), 1)

    def test_seed_determinism_and_hash(self):
        a, b, c = self.make(seed=1), self.make(seed=1), self.make(seed=2)
        self.assertTrue(np.array_equal(a["stream"], b["stream"]))
        self.assertEqual(cifar.stream_hash(a["stream"]), cifar.stream_hash(b["stream"]))
        self.assertNotEqual(cifar.stream_hash(a["stream"]), cifar.stream_hash(c["stream"]))
        # the validation split depends on split_seed only
        self.assertTrue(np.array_equal(cifar.validation_split(self.fine, 100)[1], self.val))

    def test_paired(self):
        from single_stream.stream import run_lengths
        for c in (32, 64, 256):
            s = cifar.make_schedule((3, 7), self.fine, self.coarse, self.train, 0, c, 2, paired=True)
            a, b = s["order"]["a"], s["order"]["b"]
            self.assertEqual(s["pairs"], [[a[k], b[k]] for k in range(1, 5)])
            self.assertEqual([p["kind"] for p in s["phases"]], ["pretrain"] + ["intro"] * 4 + ["resilience"])
            self.assertEqual(s["phases"][-1]["new"], s["pairs"][0])
            self.assertEqual(sum(p["length"] for p in s["phases"]), len(s["stream"]))
            for ph in s["phases"][1:]:
                seg = s["stream"][ph["start"]:ph["start"] + ph["length"]]
                self.assertFalse(np.isin(seg, self.val).any())
                self.assertEqual(len(set(seg)), len(seg))
                self.assertEqual(len(seg), 800)                      # both classes' 400 images, nothing else
                self.assertEqual(set(self.fine[seg]), set(ph["new"]))
                # alternating clusters of c: a, b, a, b, ...
                runs = run_lengths(self.fine[seg])
                self.assertTrue(all(r == c for r in runs[:2 * (400 // c)]))
                starts = self.fine[seg][np.concatenate([[0], np.cumsum(runs)[:-1]])]
                self.assertTrue((starts[1:] != starts[:-1]).all())
        # first: the given classes are the first pair (and the resilience pair), the rest from the seed
        a, b = cifar.fine_of(self.coarse, self.fine, 3), cifar.fine_of(self.coarse, self.fine, 7)
        for seed in range(4):
            s = cifar.make_schedule((3, 7), self.fine, self.coarse, self.train, seed, 64, 2, paired=True,
                                    first=(a[2], b[4]))
            self.assertEqual(s["pairs"][0], [a[2], b[4]])
            self.assertEqual(s["phases"][-1]["new"], [a[2], b[4]])
            self.assertNotIn(a[2], s["pretrain"]); self.assertNotIn(b[4], s["pretrain"])
            self.assertEqual(sorted(s["order"]["a"]), a); self.assertEqual(sorted(s["order"]["b"]), b)
        with self.assertRaises(ValueError):
            cifar.make_schedule((3, 7), self.fine, self.coarse, self.train, 0, 64, 2, paired=True, first=(b[0], a[0]))
        # the single-class mode is unchanged by the option
        self.assertTrue(np.array_equal(self.make()["stream"], cifar.make_schedule(
            (3, 7), self.fine, self.coarse, self.train, 0, 64, 2, paired=False)["stream"]))


class TestScore(unittest.TestCase):

    def test_metrics_from_records(self):
        phases = [{"kind": "pretrain", "new": None}, {"kind": "intro", "new": 5}, {"kind": "resilience", "new": 5}]

        def rec(phase, n, acc, mem=None, seen=(1, 2)):
            return {"phase": phase, "n": n, "mem": mem, "seen": list(seen), "acc": {str(k): v for k, v in acc.items()}}

        recs = [rec(0, 0, {1: .9, 2: .8, 5: .2}),
                rec(1, 0, {1: .9, 2: .8, 5: .2}),
                rec(1, 1, {1: .7, 2: .8, 5: .4}, mem=1.0),
                rec(1, 2, {1: .9, 2: .9, 5: .6}, mem=.5),
                rec(1, 2, {1: .1, 2: .1, 5: .9}, mem=.5),   # a later checkpoint at the same n: Protection only
                rec(2, 0, {1: .9, 2: .9, 5: .5}, seen=(1, 2, 5)),
                rec(2, 1, {1: .9, 2: .9, 5: .7}, mem=1.0, seen=(1, 2, 5)),
                rec(2, 2, {1: .9, 2: .9, 5: .9}, mem=1.0, seen=(1, 2, 5))]
        m = cifar.score(recs, phases, points=(1, 2))
        self.assertAlmostEqual(m["Memorisation"], .75)
        self.assertAlmostEqual(m["Generalisation"], .5)        # the first record at n = 1, 2: .4, .6
        self.assertAlmostEqual(m["zero_shot"], .2)
        self.assertNotIn("gain", m)
        self.assertAlmostEqual(m["Protection"], .1)            # worst pooled accuracy on classes 1, 2
        self.assertAlmostEqual(m["Retention"], (.1 + .1 + .9) / 3)  # the phase's last checkpoint, seen + new
        self.assertAlmostEqual(m["Resilience"], .8)
        core = [.75, .5, .1, .8]                              # Retention reported, not in Overall
        self.assertAlmostEqual(m["Overall"], np.mean(core))
        self.assertAlmostEqual(m["Overall - worst"], .1)
        self.assertAlmostEqual(m["rescaled"]["Overall - worst"], -.8)

    def test_cut_stream_scores_without_resilience(self):
        phases = [{"kind": "pretrain", "new": None}, {"kind": "intro", "new": 5}, {"kind": "resilience", "new": 5}]
        recs = [{"phase": 1, "n": n, "mem": m, "seen": [1, 2], "acc": {"1": .9, "2": .8, "5": a}}
                for n, m, a in ((0, None, .2), (1, 1.0, .4), (2, .5, .6))]
        m = cifar.score(recs, phases, points=(1, 2))
        self.assertTrue(np.isnan(m["Resilience"]))
        self.assertEqual(m["core"], ["Memorisation", "Generalisation", "Protection"])
        self.assertAlmostEqual(m["Overall"], np.mean([.75, .5, .85]))

    def test_paired_constant_predictor_scores_half(self):
        # pair (5, 6) on opposite sides; seen 1 (side of 5), 2 (side of 6). A model answering the current cluster's
        # label: right on the current class and its side, wrong on the other
        phases = [{"kind": "pretrain", "new": None}, {"kind": "intro", "new": [5, 6]},
                  {"kind": "resilience", "new": [5, 6]}]
        side = {1: 0, 5: 0, 2: 1, 6: 1}

        def rec(phase, n5, n6, current, seen=(1, 2)):
            acc = {str(f): float(side[f] == side[current]) for f in side}
            mem = {"5": 1.0 if current == 5 and n5 else (0.0 if n5 else None),
                   "6": 1.0 if current == 6 and n6 else (0.0 if n6 else None)}
            return {"phase": phase, "n": {"5": n5, "6": n6}, "mem": mem, "seen": list(seen), "acc": acc}

        recs = [rec(1, 0, 0, 1), rec(1, 1, 0, 5), rec(1, 2, 0, 5), rec(1, 2, 1, 6), rec(1, 2, 2, 6),
                rec(2, 0, 0, 6, seen=(1, 2, 5, 6)), rec(2, 1, 0, 5, seen=(1, 2, 5, 6)),
                rec(2, 2, 0, 5, seen=(1, 2, 5, 6)), rec(2, 2, 1, 6, seen=(1, 2, 5, 6)),
                rec(2, 2, 2, 6, seen=(1, 2, 5, 6))]
        m = cifar.score(recs, phases, points=(1, 2))
        for k in ("Memorisation", "Generalisation", "Protection", "Retention", "Resilience"):
            self.assertAlmostEqual(m[k], .5, msg=k)
        self.assertAlmostEqual(m["Overall"], .5)
        # no t_phase in these records: every checkpoint counts; the constant predictor is still .5
        for k in ("Memorisation (whole phase)", "Generalisation (whole phase)", "Overall (whole phase)"):
            self.assertAlmostEqual(m[k], .5, msg=k)

    def test_whole_phase_uses_regular_checkpoints_after_the_points(self):
        phases = [{"kind": "pretrain", "new": None}, {"kind": "intro", "new": [5, 6]}]

        def rec(t_phase, n, acc5, acc6, mem5, mem6):
            return {"phase": 1, "t_phase": t_phase, "n": {"5": n, "6": n}, "seen": [1, 2],
                    "mem": {"5": mem5, "6": mem6}, "acc": {"1": 1.0, "2": 1.0, "5": acc5, "6": acc6}}

        # early (the points): chance; late regular checkpoints (64, 128): learnt
        recs = [rec(0, 0, .5, .5, None, None), rec(2, 1, .5, .5, .5, .5), rec(64, 32, 1.0, 1.0, 1.0, 1.0),
                rec(128, 64, 1.0, 1.0, 1.0, 1.0)]
        m = cifar.score(recs, phases, points=(1,))
        self.assertAlmostEqual(m["Generalisation"], .5)                # n = 1: the early checkpoint only
        self.assertAlmostEqual(m["Generalisation (whole phase)"], 1.0)  # checkpoints at 64 and 128
        self.assertAlmostEqual(m["Memorisation (whole phase)"], 1.0)
        self.assertAlmostEqual(m["First pair"]["Generalisation (whole phase)"], 1.0)
        self.assertAlmostEqual(m["by_phase"]["1"]["Generalisation"], .5)
        self.assertNotIn("Other pairs", m)  # a single intro phase

    def test_first_and_other_pairs(self):
        phases = [{"kind": "pretrain", "new": None}, {"kind": "intro", "new": [5, 6]}, {"kind": "intro", "new": [7, 8]},
                  {"kind": "resilience", "new": [5, 6]}]

        def rec(phase, new, t_phase, n, a, seen):
            acc = {str(f): 1.0 for f in (1, 2, 5, 6, 7, 8)}
            acc.update({str(f): a for f in new})
            return {"phase": phase, "t_phase": t_phase, "n": {str(f): n for f in new}, "seen": seen,
                    "mem": {str(f): (a if n else None) for f in new}, "acc": acc}

        recs = [rec(1, (5, 6), 0, 0, .2, [1, 2]), rec(1, (5, 6), 64, 1, .2, [1, 2]),
                rec(2, (7, 8), 0, 0, .8, [1, 2, 5, 6]), rec(2, (7, 8), 64, 1, .8, [1, 2, 5, 6]),
                rec(3, (5, 6), 0, 0, .4, [1, 2, 5, 6, 7, 8]), rec(3, (5, 6), 64, 1, .4, [1, 2, 5, 6, 7, 8])]
        m = cifar.score(recs, phases, points=(1,))
        self.assertAlmostEqual(m["First pair"]["Generalisation (whole phase)"], .2)
        self.assertAlmostEqual(m["Other pairs"]["Generalisation (whole phase)"], .8)
        self.assertAlmostEqual(m["First pair"]["Resilience"], .4)
        self.assertAlmostEqual(m["First pair"]["Overall (whole phase)"], np.mean([.2, .2, 1.0, .4]))


if __name__ == "__main__":
    unittest.main()


class TestRewardTaskStream(unittest.TestCase):

    def setUp(self):
        self.fine, self.coarse = fake_cifar()
        self.train, _ = cifar.validation_split(self.fine, 100)

    def test_geometric_clusters(self):
        rng = np.random.default_rng(0)
        idx = {5: np.arange(400), 6: np.arange(1000, 1400)}
        order, ids = cifar.geometric_clusters(idx, 4.0, rng)
        self.assertEqual(sorted(order.tolist()), sorted(np.concatenate(list(idx.values())).tolist()))
        self.assertTrue(all((order[ids == k] < 1000).all() or (order[ids == k] >= 1000).all() for k in np.unique(ids)))
        lengths = np.bincount(ids)
        self.assertAlmostEqual(lengths.mean(), 4.0, delta=0.5)
        cls = (order >= 1000)[np.r_[0, np.flatnonzero(np.diff(ids)) + 1]]  # each cluster's class
        self.assertAlmostEqual(np.mean(cls[1:] == cls[:-1]), 0.5, delta=0.1)
        # each class keeps its given order
        self.assertTrue((np.diff(order[order < 1000]) > 0).all())

    def test_schedule_with_cluster_mean(self):
        kw = dict(paired=True, first=None)
        base = cifar.make_schedule((3, 7), self.fine, self.coarse, self.train, 0, 64, 2, **kw)
        s = cifar.make_schedule((3, 7), self.fine, self.coarse, self.train, 0, 64, 2, cluster_mean=4.0, **kw)
        pre = base["phases"][0]["length"]
        np.testing.assert_array_equal(s["stream"][:pre], base["stream"][:pre])  # pre-training unchanged
        self.assertEqual(len(s["stream"]), len(base["stream"]))
        self.assertTrue((s["clusters"][:pre] == -1).all())
        for ph_a, ph_b in zip(s["phases"], base["phases"]):
            self.assertEqual((ph_a["start"], ph_a["length"], ph_a["new"]), (ph_b["start"], ph_b["length"], ph_b["new"]))
            seg = s["stream"][ph_a["start"]:ph_a["start"] + ph_a["length"]]
            self.assertEqual(sorted(seg.tolist()),
                             sorted(base["stream"][ph_b["start"]:ph_b["start"] + ph_b["length"]].tolist()))
        c = s["clusters"][pre:]
        self.assertTrue((np.diff(c) >= 0).all())
        self.assertNotIn("clusters", base)
        with self.assertRaises(ValueError):
            cifar.make_schedule((3, 7), self.fine, self.coarse, self.train, 0, 64, 2, cluster_mean=4.0)

    def test_reward_task_metrics(self):
        phases = [{"kind": "pretrain", "start": 0, "length": 2}, {"kind": "intro", "start": 2, "length": 6}]
        steps = {"t": [2, 3, 4, 5, 6, 7], "y": [0, 0, 0, 1, 1, 1], "action": [1, 0, 0, 1, 0, 1],
                 "reward": [0, 1, 0, 0, 0, 1], "draw": [1, 1, 0, 0, 0, 1], "cluster": [0, 0, 0, 1, 1, 1]}
        m = cifar.reward_task_metrics(steps, phases)["1"]
        # cluster 0: cold = steps 2, 3 (first reward at 3), warm = 4; cluster 1: all cold until the reward at 7
        self.assertAlmostEqual(m["cold_acc"], 3 / 5)       # right: 3, 5, 7 of cold 2, 3, 5, 6, 7
        self.assertAlmostEqual(m["warm_acc"], 1.0)
        self.assertAlmostEqual(m["reward_rate"], 2 / 6)
        self.assertAlmostEqual(m["acc"], 4 / 6)
        # history: .5 at first, label 0 revealed at 2 and 3 -> right at 3, 4; wrong at 5, 6; revealed 1 at 7 -> wrong
        self.assertAlmostEqual(m["history_acc"], (0.5 + 1 + 1 + 0 + 0 + 0) / 6)


class TestGroupSchedule(unittest.TestCase):
    """The 3-way sparse-reward stream (Dave 17 Dec 2026)."""

    def setUp(self):
        self.fine, self.coarse = fake_cifar()
        self.train, _ = cifar.validation_split(self.fine, 100)

    def test_phases_cut_and_labels(self):
        g = (3, 7, 11)
        first = tuple(cifar.fine_of(self.coarse, self.fine, c)[2] for c in g)
        s = cifar.make_group_schedule(g, self.fine, self.coarse, self.train, 0, 2, 4.0, first, intro_phases=2, per_class=256)
        kinds = [p["kind"] for p in s["phases"]]
        self.assertEqual(kinds, ["pretrain", "intro", "intro", "resilience"])
        self.assertEqual(s["phases"][1]["new"], list(first))                 # the remap classes first
        self.assertEqual(s["phases"][3]["new"], s["phases"][1]["new"])
        for p in s["phases"][1:]:
            self.assertEqual(p["length"], 3 * 256)                           # each new class cut at 256 images
            seg = s["stream"][p["start"]:p["start"] + p["length"]]
            self.assertEqual(sorted(set(self.fine[seg].tolist())), sorted(p["new"]))
            self.assertEqual(len(set(seg.tolist())), len(seg))               # each image once per phase
        self.assertEqual(len(s["pretrain"]), 3)
        self.assertEqual(sum(p["length"] for p in s["phases"]), len(s["stream"]))
        y = cifar.label(self.coarse[s["stream"]], g)
        self.assertEqual(sorted(set(y.tolist())), [0, 1, 2])
        # the resilience phase re-presents the same images
        a, b = s["phases"][1], s["phases"][3]
        self.assertEqual(sorted(s["stream"][a["start"]:a["start"] + a["length"]].tolist()),
                         sorted(s["stream"][b["start"]:b["start"] + b["length"]].tolist()))

    def test_controls_and_penalty_rate(self):
        self.assertEqual(cifar._controls([5, 9]), [("5", ["9"]), ("9", ["5"])])
        self.assertEqual(cifar._controls([1, 2, 3])[0], ("1", ["2", "3"]))
        ph = [{"kind": "pretrain", "start": 0, "length": 2}, {"kind": "intro", "start": 2, "length": 4, "new": [1, 2, 3]}]
        steps = {"t": np.arange(2, 6), "y": np.array([0, 1, 2, 0]), "action": np.array([0, 2, 2, 1]),
                 "reward": np.array([1, -1, 0, 0]), "draw": np.array([True, False, True, False]), "cluster": np.arange(4)}
        m = cifar.reward_task_metrics(steps, ph)["1"]
        self.assertAlmostEqual(m["reward_rate"], 0.25)
        self.assertAlmostEqual(m["penalty_rate"], 0.25)

