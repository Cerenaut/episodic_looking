"""
Cue-delay task, v1 (Dave 7 Dec 2026; single_stream_paper plan.md "Cue-delay task"): delayed reward with working memory.

The LTM is pre-trained densely (iid, --pretrain-epochs over the pair's 10 fine classes' training images; the model's
usual sleeps) and then frozen. The stream: a cue (a validation image of the pair, random fine class, so labels ~50/50),
then --delay distractors (fresh uniform pixel noise through the frozen preprocessor), then the next cue. No boundary
signal. The agent answers every step, sampling from its output softmax; reward +1 only when the answer at the step
--delay after the cue equals the cue's label.
  --model cls  the RL-STM with a window of the last --window steps' final steered encodings (stm_context_images; 0 =
               no history, a control); learns only from rewarded steps (thinking with the answer as the label).
  --model buffered  LTM alone (frozen): answers from its own softmax, no learning (a control).
v2 (--td-gamma > 0; Dave 7 Dec 2026): the STM's episodes are chained across stream steps by TD bootstrapping
(CLSModel.enable_td): every step's answer episode samples its bias and is updated, one step later, toward
r + gamma * V(next step's first state); --no-td-label drops v1's thinking with the answer as the label on rewarded
steps. Option 1: --td-horizon N keeps N episodes and updates each N steps late toward the truncated λ-return
(--td-lambda). The test of credit assignment is a delay longer than the window (the cue's encoding has left the window by
the reward step), and whether the steered cue encoding becomes more accurate than the unbiased LTM.
v3 (--episodic; Dave 8 Dec 2026): the STM learns from rollouts of short stored image sequences ending in a reward
(CLSModel.enable_episodic; v1 and v2 learning off): --episode-len images stored, --rollouts re-simulations of each,
--rollout-groups sequences per stored reward, --burn-in unlearnt images, --unrewarded-rate. v3b: the new rewarded
sequence repeated until p(label) >= --episode-stop-p (at most --episode-max-groups groups); passes per group:
--stm-actor-updates. v3c: --answer-epsilon (exploration floor on the live answer; summary also gives the
policy's own answer's accuracy, reward_step_policy_acc) and --episode-max-groups-surprise. The images' thinking
steps are --stm-steps (k), the same live and in the rollouts.
Ablation (--ablation-cues N; Dave 8 Dec 2026): after training, N cues (the same cues in each mode) with no learning,
the policy's own answers, the window cleared at the start of each mode: steered (as trained); noise_unbiased (every
non-cue step writes the LTM's unbiased encoding to the window, cutting the relay); all_unbiased (the cue step too: no
steering in the memory at all); late_unbiased (Dave 15 Dec 2026, the multi-hop test: only the steps after the cue
has left the window, step > w, write the unbiased encoding, so with d >= 2w + 1 the answer can reach the cue only through
a memory written from a memory). Reward-step accuracy per mode in summary["ablation"], answers in ablation.npz.
Writes steps.npz (per step: cue index, step kind, label, answer, reward) and summary.json (accuracy at the reward
step overall and per bin of --bin cues; the agent's and the unbiased LTM's accuracy on cue steps; the ceiling = the
LTM's accuracy on the cues).

    PYTHONPATH=. python -m single_stream.run_cue_delay --pair 10,19 --delay 1 --window 2 --cues 3000 --model cls ... --out <dir>
"""
import json, os, sys, time
import numpy as np
import torch
from single_stream import cifar
from single_stream.datasets import StreamDataset
from single_stream.models import sample_action
from single_stream.preprocessor import featurize, load_checkpoint
from single_stream.run_stream import Tee, build_model, build_parser


def parse_args(argv=None):
    p = build_parser(__doc__)
    p.add_argument("--pair", required=True)
    p.add_argument("--cifar-root", default=os.path.expanduser("~/dev/claude/cifar-100-python"))
    p.add_argument("--val-per-class", type=int, default=100)
    p.add_argument("--pretrain-epochs", type=int, default=3)
    p.add_argument("--delay", type=int, default=1)
    p.add_argument("--window", type=int, default=2, help="cls: steps of stored encodings the STM sees (0: none)")
    p.add_argument("--cues", type=int, default=3000)
    p.add_argument("--bin", type=int, default=250)
    p.add_argument("--td-gamma", type=float, default=0.0, help="cls: v2 TD chaining with this stream discount (0: v1)")
    p.add_argument("--no-td-label", action="store_true", help="v2: no label learning on rewarded steps")
    p.add_argument("--episodic", action="store_true", help="cls: v3 episodic rollouts (see the docstring)")
    p.add_argument("--episode-len", type=int, default=8)
    p.add_argument("--rollouts", type=int, default=16)
    p.add_argument("--rollout-groups", type=int, default=2)
    p.add_argument("--burn-in", type=int, default=2)
    p.add_argument("--unrewarded-rate", type=float, default=0.125)
    p.add_argument("--episode-capacity", type=int, default=200)
    p.add_argument("--episode-stop-p", type=float, default=None, help="v3b: repeat a new rewarded sequence until p >= this")
    p.add_argument("--episode-max-groups", type=int, default=1, help="v3b: cap on its groups (1: v3)")
    p.add_argument("--episode-max-groups-surprise", type=int, default=None, help="v3c: cap when its first p(label) < .5")
    p.add_argument("--answer-epsilon", type=float, default=0.0, help="v3c: live answer uniformly random with this probability")
    p.add_argument("--stop-acc", type=float, default=None,
                   help="stop training once the policy's reward-step accuracy over the last --stop-window cues reaches "
                        "this (checked every --bin cues; Dave 17 Dec 2026, the multi-hop test)")
    p.add_argument("--stop-window", type=int, default=500)
    p.add_argument("--ablation-cues", type=int, default=0,
                   help="cls: after training, this many cues per ablation mode (no learning; see the docstring)")
    p.add_argument("--td-lambda", type=float, default=0.0, help="v2 option 1: λ of the truncated λ-return")
    p.add_argument("--td-horizon", type=int, default=1, help="v2 option 1: steps kept (each updated this many steps late)")
    args = p.parse_args(argv)
    if args.model not in ("cls", "buffered"):
        p.error("--model cls or buffered")
    args.stm_context_images = args.window if args.model == "cls" else 0
    return args


def main(argv=None):
    args = parse_args(argv)
    if os.path.exists(os.path.join(args.out, "summary.json")):
        sys.exit(f"{args.out} already has results; refusing to overwrite")
    os.makedirs(args.out, exist_ok=True)
    log = Tee(os.path.join(args.out, "log.txt"))
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    pair = tuple(int(v) for v in args.pair.split(","))
    data = cifar.load_cifar100(args.cifar_root)
    x_file, fine, coarse = data["train"]
    tr, va = cifar.validation_split(fine, args.val_per_class, args.split_seed)
    classes = cifar.fine_of(coarse, fine, pair[0]) + cifar.fine_of(coarse, fine, pair[1])
    rows = tr[np.isin(fine[tr], classes)]
    cue_rows = va[np.isin(fine[va], classes)]
    pre = load_checkpoint(args.preproc)
    x_tr, y_tr = featurize(pre, x_file[rows]), cifar.label(coarse[rows], pair)
    x_cue, y_cue = featurize(pre, x_file[cue_rows]), cifar.label(coarse[cue_rows], pair)
    gen_noise = torch.Generator().manual_seed(50_000 + args.seed)
    n_noise = args.cues * args.delay
    x_noise = featurize(pre, torch.rand(n_noise, x_file.shape[1], generator=gen_noise))
    pre_len = args.pretrain_epochs * len(rows)
    args.stm_delay = args.head_delay = pre_len
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    model = build_model(args, StreamDataset(x_tr, y_tr, fine[rows], 2, "train"), (pre.num_tokens, pre.channels))
    t0 = time.perf_counter()
    for e in range(args.pretrain_epochs):  # dense iid pre-training (STM offline)
        for i in rng.permutation(len(rows)):
            model.observe(x_tr[i:i + 1], y_tr[i:i + 1])
    ltm_net = model.ltm.net if hasattr(model, "ltm") else model.net
    with torch.no_grad():
        ltm_net.eval()
        ltm_cue_ok = (ltm_net(x_cue).argmax(1) == y_cue).numpy()
    log(f"pair {pair}  pre-training {pre_len} exposures in {time.perf_counter() - t0:.0f}s; LTM on cues {ltm_cue_ok.mean():.3f}")
    if args.model == "cls":
        model.enable_window(args.window)
        if args.episodic and args.td_gamma > 0:
            sys.exit("--episodic or --td-gamma, not both")
        if args.episodic:
            model.enable_episodic(args.episode_len, args.rollouts, args.rollout_groups, args.burn_in,
                                  args.unrewarded_rate, args.episode_capacity, seed=args.seed,
                                  stop_p=args.episode_stop_p, max_groups=args.episode_max_groups,
                                  max_groups_surprise=args.episode_max_groups_surprise,
                                  answer_epsilon=args.answer_epsilon)
        if args.td_gamma > 0:
            model.enable_td(args.td_gamma, label_learning=not args.no_td_label, lam=args.td_lambda,
                            horizon=args.td_horizon)
    act_gen = torch.Generator().manual_seed(20_000 + args.seed)
    cue_order = rng.integers(0, len(cue_rows), args.cues)
    st = {k: [] for k in ("cue", "kind", "label", "answer", "reward", "steered", "policy_answer")}
    t0, k_noise, stopped_at = time.perf_counter(), 0, None
    for c, ci in enumerate(cue_order):
        lab = int(y_cue[ci])
        for step in range(args.delay + 1):
            if step == 0:
                x = x_cue[ci:ci + 1]
            else:
                x = x_noise[k_noise:k_noise + 1]; k_noise += 1
            rewarded_step = step == args.delay
            fn = (lambda a, lab=lab, rs=rewarded_step: int(rs and a == lab))
            if args.model == "cls":
                step_fn = (model.observe_cue_episodic if args.episodic else
                           model.observe_cue_td if args.td_gamma > 0 else model.observe_cue)
                a, r = step_fn(x, fn, act_gen)
                steered = int(model.enc_window[0][0, -2:].argmax()) if args.window else -1  # final steered logits
            else:
                with torch.no_grad():
                    a = sample_action(ltm_net(x), act_gen)
                r = fn(int(a[0]))
                steered = -1
            pol = getattr(model, "last_policy_answer", None)
            for k, v in (("cue", c), ("kind", step), ("label", lab), ("answer", int(a[0])), ("reward", r),
                         ("steered", steered), ("policy_answer", int(a[0]) if pol is None else pol)):
                st[k].append(v)
        if (c + 1) % args.bin == 0:
            m = (np.array(st["kind"]) == args.delay) & (np.array(st["cue"]) >= c + 1 - args.bin)
            log(f"cues {c + 1}: reward-step accuracy {np.mean(np.array(st['reward'])[m]):.3f}  "
                f"{time.perf_counter() - t0:.0f}s")
            if args.stop_acc is not None and c + 1 >= args.stop_window:
                kind, cue = np.array(st["kind"]), np.array(st["cue"])
                w = (kind == args.delay) & (cue >= c + 1 - args.stop_window)
                acc_w = float((np.array(st["policy_answer"])[w] == np.array(st["label"])[w]).mean())
                if acc_w >= args.stop_acc:
                    log(f"stop: policy accuracy {acc_w:.3f} over the last {args.stop_window} cues >= {args.stop_acc}")
                    stopped_at = c + 1
                    break
    st = {k: np.array(v) for k, v in st.items()}
    ablation, abl_steps = {}, {}
    if args.ablation_cues and args.model == "cls":
        k_ab = 0
        x_noise_ab = featurize(pre, torch.rand(args.ablation_cues * args.delay, x_file.shape[1],
                                               generator=torch.Generator().manual_seed(60_000 + args.seed)))
        ab_order = np.random.default_rng(70_000 + args.seed).integers(0, len(cue_rows), args.ablation_cues)
        for mode in ("steered", "noise_unbiased", "all_unbiased", "late_unbiased"):
            model.enc_window.clear()
            gen_ab = torch.Generator().manual_seed(80_000 + args.seed)
            ok = []
            for c, ci in enumerate(ab_order):
                for step in range(args.delay + 1):
                    x = x_cue[ci:ci + 1] if step == 0 else x_noise_ab[(c * args.delay + step - 1):(c * args.delay + step)]
                    if mode == "late_unbiased":   # only the steps after the cue has left the window (step > w)
                        write = "unbiased" if step > args.window else "steered"
                    else:
                        write = "steered" if mode == "steered" or (mode == "noise_unbiased" and step == 0) else "unbiased"
                    a = model.observe_cue_eval(x, gen_ab, write)
                    if step == args.delay:
                        ok.append(int(a[0]) == int(y_cue[ci]))
            ablation[mode] = float(np.mean(ok))
            abl_steps[mode] = np.array(ok)
            log(f"ablation {mode}: reward-step accuracy {ablation[mode]:.3f}")
        np.savez(os.path.join(args.out, "ablation.npz"), **abl_steps)
    np.savez(os.path.join(args.out, "steps.npz"), **st)
    rs = st["kind"] == args.delay
    cs = st["kind"] == 0
    n_cues = int(st["cue"].max()) + 1
    bins = [float(st["reward"][rs & (st["cue"] // args.bin == b)].mean()) for b in range(n_cues // args.bin)]
    summary = {"reward_step_acc": float(st["reward"][rs].mean()), "reward_step_acc_bins": bins,
               "cue_step_acc": float((st["answer"][cs] == st["label"][cs]).mean()),
               "ltm_cue_ceiling": float(ltm_cue_ok.mean()), "chance": 0.5,
               "steered_cue_acc": float((st["steered"][cs] == st["label"][cs]).mean()) if args.window else None,
               "steered_cue_acc_bins": [float((st["steered"][cs & (st["cue"] // args.bin == b)] ==
                                               st["label"][cs & (st["cue"] // args.bin == b)]).mean())
                                        for b in range(n_cues // args.bin)] if args.window else None,
               "reward_step_policy_acc": float((st["policy_answer"][rs] == st["label"][rs]).mean()),
               "reward_step_policy_acc_bins": [float((st["policy_answer"][rs & (st["cue"] // args.bin == b)] ==
                                                      st["label"][rs & (st["cue"] // args.bin == b)]).mean())
                                               for b in range(n_cues // args.bin)],
               "ablation": ablation or None, "cues_run": n_cues, "stopped_at": stopped_at,
               "td_updates": len(getattr(model, "td_stats", [])),
               "rollout_updates": len(getattr(model, "ep_stats", [])),
               "last_bin": bins[-1] if bins else None, "train_time": time.perf_counter() - t0}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    log("summary " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items() if not k.endswith("_bins")}))


if __name__ == "__main__":
    main()
