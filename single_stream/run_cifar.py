"""
CIFAR-100 coarse-pair runs (single_stream/cifar.py; Dave 26 Nov 2026): any stream model (run_stream's --model and
its flags) on one pair's stream: LTM pre-training on the first fine class of each side, 8 fine-class introductions,
the resilience extension. Phase-blind: the model sees only (x, y), one sample at a time; the STM variants (--model
cls, head) come online when the pre-training ends (--stm-delay and --head-delay are set to its length).

Evaluation (no learning, random state untouched) per phase: at n = 0 (before the new class's first exposure), at
its n-th exposure for n in --points, every --check-every exposures and at the phase's end: accuracy on the
evaluation images of each of the pair's 10 fine classes, and on the new class's training images shown so far
(mem); for the STM variants also the LTM's own accuracy per fine class (acc_ltm: its output without the STM or
head; Dave 26 Nov 2026: does the LTM come to separate look-alike fine classes of the two sides after sleep?). One
JSON line per checkpoint in evals.jsonl; metrics (cifar.score) in summary.json.

    python -m single_stream.run_cifar --pair 0,1 --cluster-size 64 --preproc runs_ss/preproc/tinyimagenet_conv_c32_s0/preproc.pt \
        --net transformer --model buffered ... --out <dir>
"""
import json
import os
import sys
import time

import numpy as np
import torch

from single_stream import cifar, metrics
from single_stream.datasets import StreamDataset
from single_stream.preprocessor import featurize, load_checkpoint
from single_stream.run_stream import Tee, build_model, build_parser, rng_neutral


def parse_args(argv=None):
    p = build_parser(__doc__)
    p.add_argument("--pair", required=True, help="two coarse class indices, a,b (label 0 = a, 1 = b); or three, a,b,c "
                   "(the 3-way sparse-reward task, Dave 17 Dec 2026: cifar.make_group_schedule)")
    p.add_argument("--cifar-root", default=os.path.expanduser("~/dev/claude/cifar-100-python"))
    p.add_argument("--pretrain-epochs", type=int, default=10, help="epochs of the pre-training classes' stream")
    p.add_argument("--paired", action="store_true",
                   help="introduce the fine classes in pairs (one per side), alternating clusters, no other classes")
    p.add_argument("--first-pair", default=None,
                   help="fine classes a,b introduced first (and re-presented for resilience); default: from the seed")
    p.add_argument("--share", type=float, default=0.75, help="the new fine class's share of an introduction")
    p.add_argument("--val-per-class", type=int, default=100, help="validation images cut from each fine class")
    p.add_argument("--eval-split", default="val", choices=("val", "test"),
                   help="val: the validation images (selection, the development pair); test: the test set")
    p.add_argument("--points", default=",".join(map(str, cifar.POINTS)), help="the new class's exposures to score at")
    p.add_argument("--check-every", type=int, default=64, help="extra checkpoints every this many phase exposures")
    g = p.add_argument_group("sparse-reward task (Dave 1 Dec 2026; single_stream_paper plan.md, \"RL task\")")
    g.add_argument("--reward-p", type=float, default=None,
                   help="the task on: after the dense pre-training, a right answer is rewarded (+1) with this "
                        "probability, otherwise nothing; the answer is drawn from the model's output softmax")
    g.add_argument("--cluster-mean", type=float, default=4.0,
                   help="mean geometric cluster length in the pair phases (needs --paired)")
    g.add_argument("--store-unrewarded", type=float, default=0.125,
                   help="cls: probability an unrewarded sample is kept for STM replay")
    g.add_argument("--unrewarded-capacity", type=int, default=500, help="cls: the unrewarded samples' FIFO size")
    g.add_argument("--no-unrewarded-learning", action="store_true",
                   help="cls ablation: the STM neither learns from nor stores unrewarded samples")
    g.add_argument("--trace-window", type=int, default=0,
                   help="eligibility trace (Dave 3 Dec 2026): on a reward, credit the previous this many samples with "
                        "the rewarded label (0: off)")
    g.add_argument("--trace-weights", default="1,0.5", help="per lag 1..window: probability a sample is credited")
    g.add_argument("--trace-to", default="stm", choices=("stm", "ltm", "both"),
                   help="cls: where credited samples go (the STM thinks on them; the LTM's buffer stores them); "
                        "buffered (LTM alone): always the buffer")
    g.add_argument("--penalty-p", type=float, default=None,
                   help="sparse reward: a wrong answer gets -1 with this probability (Dave 17 Dec 2026)")
    g.add_argument("--no-penalty-learning", action="store_true", help="cls: the RL-STM ignores -1 (an ablation)")
    g.add_argument("--penalty-stop", type=float, default=None,
                   help="cls: the -1 loop thinks until p(wrong answer) <= this (default 1 - --stm-stop-p; Dave 18 Dec 2026)")
    g.add_argument("--reward-trace", default=None,
                   help="buffered: a control (Dave 17 Dec 2026): replay another run's answers and rewards (its steps.npz) "
                        "instead of the model's own, so the LTM stores exactly the samples that run was rewarded on; "
                        "the stream must be the same (checked)")
    g.add_argument("--stop-after-pretrain", action="store_true",
                   help="stop after the checkpoint that ends pretraining (screening the zero-shot structure; Dave 18 Dec 2026)")
    g.add_argument("--log-confusion", action="store_true",
                   help="each checkpoint also logs, per fine class, the counts of each predicted label on its test images "
                        "(conf; Dave 17 Dec 2026)")
    g.add_argument("--intro-phases", type=int, default=2, help="3-way task: introduction phases")
    g.add_argument("--per-class", type=int, default=256, help="3-way task: images of each introduced class")
    args = p.parse_args(argv)
    if len(args.pair.split(",")) == 3 and args.cluster_mean is None:
        # the 3-way task: sparse (or dense) reward with --reward-p, or labels on every sample without it (Dave 18 Dec 2026)
        p.error("a 3-way --pair needs --cluster-mean")
    if args.reward_trace is not None and (args.reward_p is None or args.model != "buffered"):
        p.error("--reward-trace is for --model buffered in the sparse-reward task")
    if args.reward_p is not None:
        if not args.paired:
            p.error("--reward-p needs --paired")
        if args.model not in ("buffered", "cls", "head"):
            p.error("--reward-p is implemented for --model buffered, cls and head")
    return args


def main(argv=None):
    args = parse_args(argv)
    if os.path.exists(os.path.join(args.out, "summary.json")):
        sys.exit(f"{args.out} already has results; refusing to overwrite")
    if not args.preproc:
        sys.exit("--preproc is required (the frozen CIFAR preprocessor)")
    os.makedirs(args.out, exist_ok=True)
    log = Tee(os.path.join(args.out, "log.txt"))
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    pair = tuple(int(v) for v in args.pair.split(","))
    points = sorted(int(v) for v in args.points.split(","))

    data = cifar.load_cifar100(args.cifar_root)
    x_file, fine, coarse = data["train"]
    train_idx, val_idx = cifar.validation_split(fine, args.val_per_class, args.split_seed)
    first = None if args.first_pair is None else tuple(int(v) for v in args.first_pair.split(","))
    if len(pair) == 3:
        sched = cifar.make_group_schedule(pair, fine, coarse, train_idx, args.seed, args.pretrain_epochs,
                                          args.cluster_mean, first, args.intro_phases, args.per_class)
    else:
        sched = cifar.make_schedule(pair, fine, coarse, train_idx, args.seed, args.cluster_size, args.pretrain_epochs,
                                    args.share, args.paired, first, args.cluster_mean if args.reward_p is not None else None)
    task = args.reward_p is not None
    pretrain_len = sched["phases"][0]["length"]
    args.stm_delay = args.head_delay = pretrain_len  # the STM variants come online when the pre-training ends
    stream = sched.pop("stream")
    np.save(os.path.join(args.out, "stream.npy"), stream)
    if "clusters" in sched:  # the sparse-reward streams and the 3-way streams (labels or reward)
        clusters = sched.pop("clusters")
        np.save(os.path.join(args.out, "clusters.npy"), clusters)
    if task:
        # whether a right answer at each stream position is rewarded: fixed per seed, the same for every model
        draws = np.random.default_rng([args.seed, 1]).random(len(stream)) < args.reward_p
        np.save(os.path.join(args.out, "reward_draws.npy"), draws)
        # whether a wrong answer there gets -1 (Dave 17 Dec 2026): fixed per seed, independent of the reward draws
        pen = (np.random.default_rng([args.seed, 2]).random(len(stream)) < args.penalty_p) if args.penalty_p else \
            np.zeros(len(stream), dtype=bool)
        act_gen = torch.Generator().manual_seed(20_000 + args.seed)  # the answers drawn from the output softmax
        steps = {k: [] for k in ("t", "fine", "y", "action", "reward", "draw", "cluster")}
        reward_trace = None
        if args.reward_trace is not None:
            tr_st = np.load(os.path.join(args.reward_trace, "steps.npz"))
            reward_trace = {int(t): (int(a), int(r), int(f)) for t, a, r, f in zip(tr_st["t"], tr_st["action"], tr_st["reward"], tr_st["fine"])}
    sched["stream_sha256"] = cifar.stream_hash(stream)
    with open(os.path.join(args.out, "schedule.json"), "w") as f:
        json.dump(sched, f, indent=1)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    # Frozen tokens of the pair's images only: training (stream and mem) and evaluation
    pre = load_checkpoint(args.preproc)
    classes = sched["pretrain"] + sched["introductions"]
    tr_rows = train_idx[np.isin(fine[train_idx], classes)]
    row_of = {int(i): k for k, i in enumerate(tr_rows)}
    x_tr = featurize(pre, x_file[tr_rows])
    y_tr = cifar.label(coarse[tr_rows], pair)
    if args.eval_split == "val":
        ev = val_idx[np.isin(fine[val_idx], classes)]
        x_ev, f_ev, c_ev = featurize(pre, x_file[ev]), fine[ev], coarse[ev]
    else:
        x_te, f_te, c_te = data["test"]
        ev = np.flatnonzero(np.isin(f_te, classes))
        x_ev, f_ev, c_ev = featurize(pre, x_te[ev]), f_te[ev], c_te[ev]
    evals = StreamDataset(x_ev, cifar.label(c_ev, pair), f_ev, len(pair), "eval")
    train = StreamDataset(x_tr, y_tr, fine[tr_rows], len(pair), "train")
    model = build_model(args, train, (pre.num_tokens, pre.channels))
    if task and args.model == "cls":
        from single_stream.buffers import RingBuffer, part_specs
        extra = (train.x[:1],) if args.stm_context_images else ()  # the paired STM stores each sample's predecessor
        model.enable_reward_task(RingBuffer(args.unrewarded_capacity, part_specs(train.x[:1], train.y[:1], *extra),
                                            seed=args.seed + 2), args.store_unrewarded, 30_000 + args.seed)
    if task and args.model == "cls" and args.no_unrewarded_learning:
        model.learn_zeros = False
    if task and args.model == "cls":
        model.learn_penalty = not args.no_penalty_learning
        model.penalty_stop = args.penalty_stop
    think_file = None
    if task and args.model == "cls" and args.stm_trace:  # the thinking trace (CLSModel.trace; Dave 17 Dec 2026)
        model.trace = []
        think_file = open(os.path.join(args.out, "stm_trace.jsonl"), "w")
    if task and args.trace_window > 0:
        from single_stream.models import EligibilityTrace
        weights = [float(v) for v in args.trace_weights.split(",")][:args.trace_window]
        trace = EligibilityTrace(args.trace_window, weights, 40_000 + args.seed)
        if args.model == "cls":
            model.enable_trace(trace, args.trace_to)
        else:
            model.elig = trace
    log(f"pair {pair} ({' vs '.join(data['coarse_names'][c] for c in pair)})  seed {args.seed}  "
        f"c {args.cluster_size}  order {sched['order']}  stream {len(stream)} (pre-training {pretrain_len})  "
        f"eval {args.eval_split} {len(evals)}  sha256 {sched['stream_sha256'][:12]}  memory {model.memory_values() / 1e6:.2f}M")

    paired = args.model == "cls" and args.stm_context_images
    if paired:
        # Dave 4 Dec 2026: correlation is real in this world, so a test image is paired with a partner as the stream
        # would pair it: the same fine class with probability q (the stream's rate of consecutive same-class samples
        # after the pre-training), otherwise an image of a fine class with the other label. Fixed per run.
        post = stream[pretrain_len:] if len(stream) > pretrain_len else stream
        q = float(np.mean(fine[post[1:]] == fine[post[:-1]]))
        prng = np.random.default_rng([args.seed, 3])
        lab = evals.y.numpy()
        partner = np.empty(len(f_ev), dtype=np.int64)
        for i in range(len(f_ev)):
            same = np.flatnonzero((f_ev == f_ev[i]) & (np.arange(len(f_ev)) != i))
            other = np.flatnonzero(lab != lab[i])
            partner[i] = prng.choice(same) if prng.random() < q else prng.choice(other)
        np.save(os.path.join(args.out, "eval_partners.npy"), partner)
        log(f"paired STM: eval partners same class with q = {q:.3f} (stream rate)")
        x_partner = evals.x[torch.from_numpy(partner)]

    def eval_main():
        if not paired:
            return metrics.evaluate_variants(model, evals)["main"]
        out = []
        for i in range(0, len(evals), 2000):
            out.append(model.predict_variants(evals.x[i:i + 2000], x_partner[i:i + 2000])["stm"].argmax(1).numpy())
        return np.concatenate(out)

    ev_file = open(os.path.join(args.out, "evals.jsonl"), "w")
    records = []
    t = 0
    train_time = eval_time = 0.0
    seen = []
    for i, ph in enumerate(sched["phases"]):
        seg = stream[ph["start"]:ph["start"] + ph["length"]]
        if args.max_exposures:  # smoke tests and timing only: cut the stream
            seg = seg[:max(0, args.max_exposures - ph["start"])]
            if len(seg) == 0:
                break
        new = ph["new"]
        news = new if isinstance(new, list) else [] if new is None else [new]
        shown = {f: [] for f in news}  # rows of each new class's images shown so far in this phase
        shown_prev = {f: [] for f in news}  # and of the stream sample before each (the paired STM's context)
        ns = {f: 0 for f in news}
        online_correct = 0

        def checkpoint(t_phase):
            nonlocal eval_time
            t0 = time.perf_counter()
            with rng_neutral():
                p = eval_main()
                mems = {}
                for f in news:
                    if shown[f]:
                        rows = torch.tensor(shown[f])
                        kw = {"prev": x_tr[torch.tensor(shown_prev[f])]} if paired else {}
                        mems[f] = float((model.predict(x_tr[rows], **kw).argmax(1) == y_tr[rows]).float().mean())
                    else:
                        mems[f] = None
                # the LTM's own answer (no STM or head): does the LTM itself come to separate look-alike classes?
                p_ltm = metrics.evaluate(model.ltm, evals) if hasattr(model, "ltm") else None
            correct = p == evals.y.numpy()
            if isinstance(new, list):
                n, mem = {str(f): ns[f] for f in news}, {str(f): mems[f] for f in news}
            else:
                n, mem = (ns[new], mems[new]) if news else (0, None)
            rec = {"t": t, "phase": i, "kind": ph["kind"], "new": new, "n": n, "t_phase": t_phase,
                   "seen": list(seen), "mem": mem,
                   "acc": {str(f): float(correct[f_ev == f].mean()) for f in classes},
                   "acc_ltm": None if p_ltm is None else
                   {str(f): float((p_ltm == evals.y.numpy())[f_ev == f].mean()) for f in classes},
                   "online_acc": online_correct / t_phase if t_phase else None}
            if args.log_confusion:
                rec["conf"] = {str(f): np.bincount(p[f_ev == f], minlength=len(pair)).tolist() for f in classes}
            eval_time += time.perf_counter() - t0
            records.append(rec)
            ev_file.write(json.dumps(rec) + "\n")
            ev_file.flush()
            return rec

        if ph["kind"] != "pretrain":
            checkpoint(0)
            if args.stop_after_pretrain:
                ev_file.close()
                json.dump({"stopped_after_pretrain": True}, open(os.path.join(args.out, "summary.json"), "w"))
                log("stopped after pretraining (--stop-after-pretrain)")
                return
        for j, idx in enumerate(seg):
            r = row_of[int(idx)]
            t0 = time.perf_counter()
            if task and ph["kind"] != "pretrain":
                pos, yy = ph["start"] + j, int(y_tr[r])
                if reward_trace is not None:
                    ta, tr_r, tf = reward_trace[pos]
                    assert tf == int(fine[idx]), f"--reward-trace: a different stream at {pos}"
                    a, rew = model.observe_reward(x_tr[r:r + 1], lambda act: tr_r, act_gen, force_action=ta)
                else:
                    a, rew = model.observe_reward(
                        x_tr[r:r + 1], lambda act: 1 if (act == yy and draws[pos]) else (-1 if (act != yy and pen[pos]) else 0),
                        act_gen)
                pred = a
                while think_file is not None and model.trace:
                    think_file.write(json.dumps({**model.trace.pop(0), "t": pos, "fine": int(fine[idx]), "y": yy,
                                                 "action": int(a[0]), "reward": rew}) + "\n")
                for k, v in (("t", pos), ("fine", int(fine[idx])), ("y", yy), ("action", int(a[0])),
                             ("reward", rew), ("draw", bool(draws[pos])), ("cluster", int(clusters[pos]))):
                    steps[k].append(v)
            else:
                pred = model.observe(x_tr[r:r + 1], y_tr[r:r + 1])
            train_time += time.perf_counter() - t0
            online_correct += int(pred[0] == y_tr[r])
            t += 1
            hit = False
            f = int(fine[idx])
            if f in ns:
                ns[f] += 1
                shown[f].append(r)
                pos = ph["start"] + j
                shown_prev[f].append(row_of[int(stream[pos - 1])] if pos > 0 else r)
                hit = ns[f] in points
            if hit or (j + 1) % args.check_every == 0 or j + 1 == len(seg):
                if ph["kind"] == "pretrain" and j + 1 < len(seg) and (j + 1) % (args.check_every * 8):
                    continue  # pre-training: sparser checkpoints
                rec = checkpoint(j + 1)
        shown_classes = sched["pretrain"] if new is None else seen + [f for f in news if f not in seen]
        acc_seen = np.mean([rec["acc"][str(f)] for f in shown_classes])
        log(f"phase {i} {ph['kind']} new {new} ({', '.join(data['fine_names'][f] for f in news) or '-'}): "
            f"end acc on seen classes {acc_seen:.3f}  online {online_correct / len(seg):.3f}  "
            f"train {train_time:.0f}s eval {eval_time:.0f}s")
        if ph["kind"] == "pretrain":
            seen.extend(sched["pretrain"])
        else:
            seen.extend(f for f in news if f not in seen)

    ev_file.close()
    summary = {"metrics": cifar.score(records, sched["phases"], points), "stream_sha256": sched["stream_sha256"],
               "exposures": t, "train_time": train_time, "eval_time": eval_time,
               "ms_per_step": 1000 * train_time / max(t, 1)}
    if hasattr(model, "record_utilisation") and model.online:
        model.record_utilisation()  # the last STM's lifetime
        if model.util_history:
            summary["stm_utilisation"] = {k: float(np.mean([h[k] for h in model.util_history]))
                                          for k in model.util_history[0]}
            summary["stm_utilisation"]["lifetimes"] = len(model.util_history)
    if task:
        np.savez(os.path.join(args.out, "steps.npz"), **{k: np.array(v) for k, v in steps.items()})
        summary["reward_task"] = cifar.reward_task_metrics(steps, sched["phases"])
        tr = getattr(model, "elig", None)
        if tr is not None:
            summary["reward_task"]["trace_credited"] = tr.credited
        log("reward task " + json.dumps({k: round(v, 4) for k, v in summary["reward_task"]["intro_mean"].items()}))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log("metrics " + json.dumps({k: round(v, 4) for k, v in summary["metrics"].items() if isinstance(v, float)}))
    log(f"done  {summary['ms_per_step']:.2f} ms/step")


if __name__ == "__main__":
    main()
