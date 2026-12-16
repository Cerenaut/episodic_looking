"""
Unit tests of the RL STM (environment/mnist/mnist_model.py, single_stream/stm.py), the encoder's idle-cell
recruitment and the CLS model's scheduling. The learning tests run the whole stack on a frozen random transformer.
"""
import copy
import math
import unittest

import torch

from environment.mnist.mnist_model import MnistModel, MnistModelConfig
from model.sparse.sparse_distributed_encoder import SparseDistributedEncoder
from model.transformer import BiasableTransformer
from single_stream.buffers import PriorityBuffer, RingBuffer, part_specs
from single_stream.models import BufferedReplayLTM, CLSModel
from single_stream.stm import RLSTM


def make_stm(steps=3, history=3, hidden=200, sparsity=16, mode="where", **cfg):
    torch.manual_seed(0)
    net = BiasableTransformer(num_tokens=49, token_size=8, num_classes=10, d_model=16, heads=2, bias_mode=mode)
    config = MnistModelConfig(encoder_sparsity=sparsity, history_size=history, model_hidden_size=hidden,
                              num_classes=10, **cfg)
    model = MnistModel(config, encoded_size=net.d_model, bias_size=net.bias_size)
    return net, RLSTM(net, model, steps=steps)


class TestReturnsAndRewards(unittest.TestCase):

    def setUp(self):
        _, self.stm = make_stm()
        self.m = self.stm.model

    def test_terminal_reward_mc_gamma1_is_final_score_everywhere(self):
        scores = [torch.tensor([0.1, 0.5]), torch.tensor([0.2, 0.4]), torch.tensor([0.3, 0.9]), torch.tensor([0.7, 0.2])]
        r = self.m.episode_rewards(scores)
        torch.testing.assert_close(r, torch.tensor([[0., 0.], [0., 0.], [0.7, 0.2]]))
        g = self.m.returns(r, torch.zeros_like(r))
        torch.testing.assert_close(g, torch.tensor([[0.7, 0.2]] * 3))

    def test_improvement_rewards_telescope(self):
        self.m.config.reward_type = "accuracy-improvement"
        scores = [torch.rand(4) for _ in range(5)]
        g = self.m.returns(self.m.episode_rewards(scores), torch.zeros(4, 4))
        torch.testing.assert_close(g[0], scores[-1] - scores[0])
        torch.testing.assert_close(g[2], scores[-1] - scores[2])

    def test_discount_and_td(self):
        self.m.config.discount_factor = 0.5
        r = torch.tensor([[1.], [2.], [4.]])
        torch.testing.assert_close(self.m.returns(r, torch.zeros_like(r)), torch.tensor([[3.], [4.], [4.]]))
        self.m.config.returns = "td"
        v = torch.tensor([[10.], [20.], [30.]])
        torch.testing.assert_close(self.m.returns(r, v), torch.tensor([[11.], [17.], [4.]]))  # terminal after last

    def test_accuracy_reward_is_p_of_label(self):
        logits = torch.randn(3, 10)
        y = torch.tensor([1, 4, 7])
        p = torch.softmax(logits, 1)[torch.arange(3), y]
        torch.testing.assert_close(self.m.get_class_accuracy_reward(logits, y), p)


class TestEpisode(unittest.TestCase):

    def test_shapes_and_unbiased_first_step(self):
        net, stm = make_stm()
        x, y = torch.rand(5, 49 * 8), torch.randint(10, (5,))
        res = stm.episode(x, y)
        self.assertEqual(tuple(res["logits"].shape), (4, 5, 10))
        self.assertEqual(tuple(res["values"].shape), (3, 5))
        self.assertEqual(tuple(res["bias"].shape), (3, 5, 49))
        torch.testing.assert_close(res["logits"][0], net.eval()(x))

    def test_history_holds_latest_observations_and_first(self):
        net, stm = make_stm(steps=4, history=2)
        seen = []
        orig = stm.model.do_critic
        stm.model.do_critic = lambda inp, ctx=None, active=None: (seen.append(inp.clone()), orig(inp, ctx, active))[1]
        x = torch.rand(1, 49 * 8)
        res = stm.episode(x)
        O = stm.model.observation_size
        out0 = net.run(x)
        o0 = torch.cat([out0["features"], torch.zeros(1, 49), out0["logits"]], 1)
        torch.testing.assert_close(seen[0][:, -O:], o0)                    # "first" key after the history
        torch.testing.assert_close(seen[0][:, O:2 * O], o0)               # newest slot at step 0
        torch.testing.assert_close(seen[0][:, :O], torch.zeros(1, O))     # empty slot
        out2 = net.run(x, res["bias"][1])
        o2 = torch.cat([out2["features"], res["bias"][1], out2["logits"]], 1)
        torch.testing.assert_close(seen[2][:, O:2 * O], o2, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(seen[3][:, -O:], o0)                   # first kept after it leaves the window

    def test_evaluation_has_no_side_effects(self):
        net, stm = make_stm(recruit_rate=0.1, recruit_idle_steps=0)
        before = copy.deepcopy([p.detach().clone() for p in stm.model.get_trainable_parameters()])
        rw = stm.model.model_actor.recruit_weight.clone()
        with torch.no_grad():
            stm.episode(torch.rand(7, 49 * 8))
        for a, b in zip(before, stm.model.get_trainable_parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(rw, stm.model.model_actor.recruit_weight, atol=0, rtol=0)
        self.assertEqual(stm.episodes, 0)

    def test_mean_policy_is_deterministic(self):
        _, stm = make_stm()
        x = torch.rand(3, 49 * 8)
        torch.testing.assert_close(stm.episode(x)["logits"], stm.episode(x)["logits"], atol=0, rtol=0)

    def test_learning_changes_parameters(self):
        _, stm = make_stm()
        before = [p.detach().clone() for p in stm.model.get_trainable_parameters()]
        stm.episode(torch.rand(1, 49 * 8), torch.tensor([3]), learn=True)
        changed = sum(int(not torch.equal(a, b)) for a, b in zip(before, stm.model.get_trainable_parameters()))
        self.assertGreater(changed, 0)
        self.assertEqual(stm.episodes, 1)

    def test_update_diagnostics(self):
        _, stm = make_stm()
        grouped = {id(p) for ps in stm.param_groups.values() for p in ps}
        self.assertEqual(grouped, {id(p) for p in stm.model.get_trainable_parameters()})
        self.assertIsNone(stm.last_update)
        stm.episode(torch.rand(1, 49 * 8), torch.tensor([3]), learn=True)
        for group in stm.param_groups:
            self.assertGreater(stm.last_update[f"grad_{group}"], 0)
        self.assertIn("advantage", stm.last_update)


def objects(n, k, protos, g):
    """Synthetic token images: 49 noise tokens of size 8, k of them carrying class prototypes at random positions.
    Returns (x [n, 392], classes [n, k])."""
    x = 0.3 * torch.randn(n, 49, 8, generator=g)
    cls = torch.randint(10, (n, k), generator=g)
    pos = torch.stack([torch.randperm(49, generator=g)[:k] for _ in range(n)])
    for j in range(k):
        x[torch.arange(n), pos[:, j]] += protos[cls[:, j]]
    return x.reshape(n, -1), cls


def trained_ltm(mode):
    """A transformer trained on single-object images (accuracy 1.0). On two-object images labelled by the first
    object it is often wrong, and a bias can fix it: the optimal per-image bias raises mean p(y) from ~0.38 to ~0.83
    (where) / ~0.99 (what) on the 8 images used below."""
    g = torch.Generator().manual_seed(0)
    protos = 2 * torch.randn(10, 8, generator=g)
    torch.manual_seed(0)
    net = BiasableTransformer(num_tokens=49, token_size=8, num_classes=10, d_model=16, heads=2, bias_mode=mode)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(400):
        x, c = objects(64, 1, protos, g)
        loss = torch.nn.functional.cross_entropy(net(x), c[:, 0])
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p in net.parameters():
        p.requires_grad_(False)
    x, c = objects(8, 2, protos, torch.Generator().manual_seed(5))
    return net.eval(), x, c[:, 0]


class TestLearning(unittest.TestCase):
    """End to end on a frozen trained LTM: the STM must learn biases that raise p(y) on fixed two-object images.
    Tests the sign of the policy gradient, the critic and the plumbing between them."""

    def run_bandit(self, mode, reward, episodes):
        net, x, y = trained_ltm(mode)
        torch.manual_seed(0)
        config = MnistModelConfig(encoder_sparsity=16, history_size=2, model_hidden_size=200, num_classes=10,
                                  reward_type=reward, loss_actor_scale=0.1, policy_std=0.5)
        stm = RLSTM(net, MnistModel(config, encoded_size=net.d_model, bias_size=net.bias_size), steps=2, lr=0.02)
        for i in range(episodes):
            j = i % len(x)
            stm.episode(x[j:j + 1], y[j:j + 1], learn=True)
        res = stm.episode(x, y)
        return res["scores"][0].mean().item(), res["scores"][-1].mean().item(), res

    def test_where_terminal(self):
        unbiased, after, res = self.run_bandit("where", "terminal-accuracy", 2000)
        self.assertGreater(after, unbiased + 0.05, (unbiased, after))
        # the critic tracks the outcome: the last pre-action value is close to the final score on average
        self.assertLess(abs(res["values"][-1].mean().item() - after), 0.15)

    def test_what_improvement(self):
        unbiased, after, _ = self.run_bandit("what", "accuracy-improvement", 2000)
        self.assertGreater(after, unbiased + 0.05, (unbiased, after))


class TestBiasBasis(unittest.TestCase):

    def test_grid_basis_upsamples(self):
        from single_stream.stm import grid_basis
        b = grid_basis(2)
        self.assertEqual(tuple(b.shape), (4, 49))
        torch.testing.assert_close(b.sum(0), torch.ones(49))           # every token in exactly one cell
        m = (torch.tensor([[1., 2., 3., 4.]]) @ b).reshape(7, 7)
        self.assertEqual(m[0, 0].item(), 1.0)
        self.assertEqual(m[6, 6].item(), 4.0)
        torch.testing.assert_close(grid_basis(7), torch.eye(49))

    def test_episode_with_basis(self):
        from single_stream.stm import grid_basis
        torch.manual_seed(0)
        net = BiasableTransformer(num_tokens=49, token_size=8, num_classes=10, d_model=16, heads=2)
        b = grid_basis(3)
        model = MnistModel(MnistModelConfig(encoder_sparsity=16, history_size=2, model_hidden_size=100,
                                            num_classes=10), encoded_size=16, bias_size=9)
        stm = RLSTM(net, model, steps=2, bias_basis=b)
        x = torch.rand(2, 49 * 8)
        res = stm.episode(x, torch.tensor([1, 2]), learn=True)
        self.assertEqual(tuple(res["bias"].shape), (2, 2, 9))
        torch.testing.assert_close(res["logits"][-1], net.eval().run(x, res["bias"][-1] @ b)["logits"])


class TestEpisodeInputs(unittest.TestCase):

    def test_clique_constant_over_episode(self):
        """The clique is chosen from the unbiased first observation only, so it is the same at every step, for the
        actor and the critic, whatever biases the actor applies."""
        _, stm = make_stm(steps=5, history=2)
        x = torch.rand(3, 49 * 8)
        res = stm.episode(x, torch.tensor([1, 2, 3]), learn=True)
        for key in ("active_actor", "active_critic"):
            first = res[key][0].sort(1).values
            for a in res[key][1:]:
                torch.testing.assert_close(a.sort(1).values, first, atol=0, rtol=0)

    def test_step_input(self):
        net, stm = make_stm(steps=3, history=2, step_input=True)
        res = stm.episode(torch.rand(2, 49 * 8), torch.tensor([0, 1]), learn=True)
        self.assertEqual(tuple(res["logits"].shape), (4, 2, 10))

    def test_class_bonus(self):
        classes = torch.tensor([[3, 1], [3, 2], [5, 2], [3, 1], [7, 4]])  # [T + 1, B], step 0 = unbiased
        novel = MnistModel.novel_classes(classes)
        torch.testing.assert_close(novel, torch.tensor([[0., 1.], [1., 0.], [0., 0.], [1., 1.]]))
        _, stm = make_stm(reward_type="accuracy-improvement", class_bonus=0.05)
        scores = [torch.zeros(2)] * 5
        torch.testing.assert_close(stm.model.episode_rewards(scores, classes), 0.05 * novel)


class TestIncremental(unittest.TestCase):

    def test_bias_is_cumulative_and_observed(self):
        net, stm = make_stm(steps=3, history=3)
        stm.incremental = True
        x = torch.rand(2, 49 * 8)
        res = stm.episode(x, torch.tensor([1, 2]), learn=True)
        torch.testing.assert_close(res["bias"], torch.cumsum(res["actions"], 0))
        torch.testing.assert_close(res["logits"][-1], net.eval().run(x, res["bias"][-1])["logits"])

    def test_absolute_by_default(self):
        _, stm = make_stm(steps=2, history=2)
        res = stm.episode(torch.rand(2, 49 * 8))
        torch.testing.assert_close(res["bias"], res["actions"])


class TestRecruitment(unittest.TestCase):

    def test_idle_cells_are_recruited_and_active_cells_are_not(self):
        torch.manual_seed(0)
        enc = SparseDistributedEncoder(input_key_size=20, memory_size=50, sparsity=5, device=torch.device("cpu"),
                                       recruit_rate=0.05, recruit_idle_steps=3)
        x = torch.rand(1, 20)
        first = enc.encode(x)
        winners = set(first.flatten().tolist())
        for _ in range(3):  # idle period not yet over: nothing recruited
            self.assertEqual(enc.recruit(x, enc.encode(x)), 0)
        n = enc.recruit(x, enc.encode(x))
        self.assertEqual(n, 50 - 5)  # every never-active cell, none of the winners
        rows = enc.recruit_weight.abs().sum(1) > 0
        self.assertFalse(any(rows[w] for w in winners))
        for _ in range(200):  # with the same input, recruits eventually displace the original clique
            enc.recruit(x, enc.encode(x))
        self.assertNotEqual(set(enc.encode(x).flatten().tolist()), winners)
        self.assertEqual(enc.num_values(), 50 * 20 + 50)

    def test_off_by_default(self):
        enc = SparseDistributedEncoder(input_key_size=20, memory_size=50, sparsity=5, device=torch.device("cpu"))
        x = torch.rand(1, 20)
        self.assertEqual(enc.recruit(x, enc.encode(x)), 0)
        self.assertEqual(enc.num_values(), 0)


class TestCLSScheduling(unittest.TestCase):

    def test_repeats_and_replay_ratio(self):
        net, stm = make_stm(steps=2, history=2)
        buffer = PriorityBuffer(50, part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long)))
        ltm = BufferedReplayLTM(net, lr=0.01, buffer=buffer, batch=4, period=4)
        cls = CLSModel(ltm, stm, repeats=3, replay_ratio=2.5)
        for i in range(4):
            cls.observe(torch.rand(1, 49 * 8), torch.tensor([i]))
        # first exposure: buffer empty before the LTM step, so its replay draws are skipped
        self.assertEqual(cls.replay_episodes, 10 - 2)
        self.assertEqual(stm.episodes, 4 * 3 + cls.replay_episodes)
        self.assertEqual(ltm.updates, 1)
        v = cls.predict_variants(torch.rand(6, 49 * 8))
        self.assertEqual(set(v), {"stm", "ltm"})

    def _cls(self, period=4, **kw):
        net, stm = make_stm(steps=2, history=2)
        buffer = PriorityBuffer(50, part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long)))
        ltm = BufferedReplayLTM(net, lr=0.01, buffer=buffer, batch=4, period=period)
        initial = copy.deepcopy(stm.model)
        factory = lambda: RLSTM(net, copy.deepcopy(initial), steps=2)
        return CLSModel(ltm, stm, stm_factory=factory, **kw), initial

    def test_reset_after_each_sleep(self):
        cls, initial = self._cls(period=4, repeats=2, reset_on_sleep=True)
        first = cls.stm
        for i in range(10):
            cls.observe(torch.rand(1, 49 * 8), torch.tensor([i % 10]))
        self.assertEqual(cls.ltm.updates, 2)
        self.assertEqual(cls.resets, 2)
        self.assertIsNot(cls.stm, first)
        # the STM after the last reset learned only from exposures 9 and 10: 2 x 2 live episodes
        self.assertEqual(cls.stm.episodes, 4)
        self.assertEqual(cls.stm.episodes + cls.stm_episodes_before, cls.live_episodes)
        # a fresh STM starts from the initial weights
        fresh = cls.stm_factory()
        for a, b in zip(fresh.model.get_trainable_parameters(), initial.get_trainable_parameters()):
            torch.testing.assert_close(a, b)

    def test_reset_every_n_sleeps(self):
        cls, _ = self._cls(period=4, repeats=2, reset_on_sleep=True, reset_every=2)
        first = cls.stm
        for i in range(10):  # sleeps after exposures 4 and 8: only the second resets
            cls.observe(torch.rand(1, 49 * 8), torch.tensor([i % 10]))
            if i == 6:
                self.assertIs(cls.stm, first)
        self.assertEqual((cls.ltm.updates, cls.sleeps, cls.resets), (2, 2, 1))
        self.assertIsNot(cls.stm, first)
        self.assertEqual(cls.stm.episodes, 4)  # exposures 9 and 10
        self.assertEqual(cls.stm.episodes + cls.stm_episodes_before, cls.live_episodes)
        with self.assertRaises(ValueError):
            self._cls(reset_on_sleep=True, reset_every=-1)

    def test_reset_every_zero_is_never(self):
        cls, _ = self._cls(period=4, repeats=2, reset_on_sleep=True, reset_every=0)
        first = cls.stm
        for i in range(10):
            cls.observe(torch.rand(1, 49 * 8), torch.tensor([i % 10]))
        self.assertEqual((cls.ltm.updates, cls.sleeps, cls.resets), (2, 2, 0))
        self.assertIs(cls.stm, first)
        self.assertEqual(cls.stm.episodes, cls.live_episodes)

    def test_shared_recent_replay(self):
        cls, _ = self._cls(period=4, repeats=2, interleave=1, reset_on_sleep=True, recency_halflife=0.01)
        replays = []
        for i in range(6):
            real = type(cls.stm).episode.__get__(cls.stm)  # the unwrapped method (resets replace the STM)
            def spy(x, y=None, _real=real, _i=i, **kw):
                if y is not None and int(y) != _i:
                    replays.append(int(y))
                return _real(x, y, **kw)
            cls.stm.episode = spy
            cls.observe(torch.rand(1, 49 * 8), torch.tensor([i]))
        # from the second exposure, the one interleaved replay is the latest LTM buffer sample (exposure i - 1)
        self.assertEqual(replays, [0, 1, 2, 3, 4])
        self.assertEqual(cls.replay_episodes, 5)
        self.assertEqual(cls.ltm.buffer.written, 6)
        for bad in (dict(recency_halflife=0.0), dict(recency_halflife=8.0, stm_buffer=cls.ltm.buffer)):
            with self.assertRaises(ValueError):
                self._cls(**bad)

    def test_own_stm_buffer(self):
        specs = part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long))
        for own in (RingBuffer(3, specs), PriorityBuffer(3, specs, alpha_evict=3, alpha_replay=1)):
            cls, _ = self._cls(period=4, repeats=2, interleave=1, reset_on_sleep=True, stm_buffer=own)
            ltm_written = []
            for i in range(10):
                cls.observe(torch.rand(1, 49 * 8), torch.tensor([i % 10]))
                ltm_written.append(cls.ltm.buffer.written)
            # every live sample goes to both buffers; the STM's own buffer is kept through the sleeps
            self.assertEqual(own.written, 10)
            self.assertEqual(own.size, 3)
            self.assertEqual(cls.ltm.buffer.written, 10)
            self.assertEqual(cls.resets, 2)
            # one interleaved replay per exposure, drawn from the STM's buffer (non-empty from the second write)
            self.assertEqual(cls.replay_episodes, 9)
            self.assertGreater(cls.memory_values(), cls.ltm.memory_values() + cls.stm.num_values())

    def test_trace_does_not_change_training(self):
        xs = torch.rand(10, 49 * 8)
        runs = []
        for traced in (False, True):
            torch.manual_seed(0)
            cls, _ = self._cls(period=4, repeats=6, block=2, stop_p=1.1, interleave=1, reset_on_sleep=True)
            if traced:
                cls.trace = []
            preds = [int(cls.observe(xs[i:i + 1], torch.tensor([i % 10]))) for i in range(10)]
            runs.append((preds, cls.predict(xs), cls))
        self.assertEqual(runs[0][0], runs[1][0])
        torch.testing.assert_close(runs[0][1], runs[1][1])
        trace = runs[1][2].trace
        self.assertEqual(len(trace), 10)
        self.assertEqual(trace[0]["stop"], "cap")
        self.assertEqual(trace[0]["repeats"], 6)
        self.assertEqual([b[0] for b in trace[0]["blocks"]], [2, 4])   # no probe after the last repeat
        self.assertEqual(len(trace[-1]["blocks"][0]), 3)               # probe after the following replay

    def test_factorial_probe_leaves_training_unchanged(self):
        from single_stream import stm_probe
        xs = torch.rand(8, 49 * 8)
        runs = []
        for probed in (False, True):
            torch.manual_seed(0)
            cls, _ = self._cls(period=4, repeats=4, block=2, stop_p=1.1, interleave=1, reset_on_sleep=True)
            preds = []
            for i in range(8):
                x, y = xs[i:i + 1], torch.tensor([i % 10])
                if probed and i in (2, 5):
                    recs = stm_probe.probe(cls, x, y, temperature=4.0, ceiling_repeats=6)
                    self.assertEqual(len(recs), 9)
                    self.assertEqual(recs[-1]["repeats"], 6)
                    self.assertEqual({(r["stm"], r["replay"], r["temperature"]) for r in recs[:8]},
                                     {(a, b, c) for a in ("as_is", "fresh") for b in (True, False) for c in (1.0, 4.0)})
                    self.assertIsNone(cls.trace)
                preds.append(int(cls.observe(x, y)))
            runs.append((preds, cls.predict(xs)))
        self.assertEqual(runs[0][0], runs[1][0])
        torch.testing.assert_close(runs[0][1], runs[1][1])

    def test_oracle_bias_raises_p_and_leaves_model_unchanged(self):
        from single_stream import stm_probe
        torch.manual_seed(0)
        cls, _ = self._cls(period=100, repeats=2)
        x, y = torch.rand(1, 49 * 8), torch.tensor([3])
        cls.observe(x, y)
        before = cls.predict(x)
        params = [q.detach().clone() for q in cls.stm.ltm.parameters()]
        recs = stm_probe.oracle(cls, x, y, scales=(1, 4), steps=50, record=(0, 50))
        self.assertEqual([r["oracle_scale"] for r in recs], [1, 4])
        self.assertAlmostEqual(recs[1]["bias_scale"], 4 * recs[0]["bias_scale"], places=5)
        for r in recs:
            self.assertGreater(r["p_end"], r["p"][0][1])
        self.assertGreaterEqual(recs[1]["p_end"], recs[0]["p_end"] - 1e-6)
        torch.testing.assert_close(cls.predict(x), before)
        for q, q0 in zip(cls.stm.ltm.parameters(), params):
            self.assertTrue(q.requires_grad)
            torch.testing.assert_close(q, q0)

    def test_reward_probe_sets_reward_and_leaves_training_unchanged(self):
        from single_stream import stm_probe
        xs = torch.rand(6, 49 * 8)
        runs = []
        for probed in (False, True):
            torch.manual_seed(0)
            cls, _ = self._cls(period=4, repeats=4, block=2, stop_p=1.1, interleave=1, reset_on_sleep=True)
            reward = cls.stm.model.config.reward_type
            preds = []
            for i in range(6):
                x, y = xs[i:i + 1], torch.tensor([i % 10])
                if probed and i == 3:
                    recs = stm_probe.rewards(cls, x, y, repeats=6, log_p_floor=1e-8, margin_clip=20.0)
                    self.assertEqual([r["reward"] for r in recs], ["accuracy", "log-accuracy", "margin"])
                    self.assertTrue(all(r["repeats"] == 6 for r in recs))
                    self.assertEqual(cls.stm.model.config.reward_type, reward)
                    self.assertIsNone(cls.trace)
                preds.append(int(cls.observe(x, y)))
            runs.append((preds, cls.predict(xs)))
        self.assertEqual(runs[0][0], runs[1][0])
        torch.testing.assert_close(runs[0][1], runs[1][1])

    def test_reward_clips_are_configurable(self):
        import dataclasses
        logits, y = torch.tensor([[0.0, 0.0, 0.0], [0.0, 30.0, 0.0]]), torch.tensor([0, 0])
        _, stm = make_stm(reward_type="log-accuracy")
        stm.model.config = dataclasses.replace(stm.model.config, log_p_floor=math.log(1e-8))
        self.assertAlmostEqual(float(stm.model.step_score(logits, y)[1]), math.log(1e-8), places=4)
        _, stm = make_stm(reward_type="margin")
        stm.model.config = dataclasses.replace(stm.model.config, margin_clip=20.0)
        torch.testing.assert_close(stm.model.step_score(logits, y), torch.tensor([0.0, -20.0]))

    def test_accuracy_log_reward(self):
        import dataclasses
        logits, y = torch.tensor([[2.0, 0.0, -1.0], [0.0, 30.0, 0.0]]), torch.tensor([0, 0])
        _, stm = make_stm(reward_type="accuracy-log")
        floor = math.log(1e-8)
        stm.model.config = dataclasses.replace(stm.model.config, log_p_floor=floor, log_weight=0.5)
        s = stm.model.step_score(logits, y)
        lp = torch.log_softmax(logits[0], 0)[0]
        torch.testing.assert_close(s[0], lp.exp() + 0.5 * (lp - floor) / abs(floor))
        self.assertAlmostEqual(float(s[1]), 1e-8, places=6)   # clipped: the log term is 0, p(y) the floor
        self.assertIn("accuracy-log", MnistModel.REWARD_TYPES)

    def test_no_reset_by_default(self):
        cls, _ = self._cls(period=4, repeats=2)
        first = cls.stm
        for i in range(8):
            cls.observe(torch.rand(1, 49 * 8), torch.tensor([i]))
        self.assertIs(cls.stm, first)
        self.assertEqual(cls.resets, 0)

    def test_adaptive_repeats_stop_and_cap(self):
        cls, _ = self._cls(repeats=8, block=2, stop_p=0.0)
        cls.observe(torch.rand(1, 49 * 8), torch.tensor([3]))
        self.assertEqual(cls.live_episodes, 2)   # stopped after the first block
        cls, _ = self._cls(repeats=8, block=2, stop_p=1.1)
        cls.observe(torch.rand(1, 49 * 8), torch.tensor([3]))
        self.assertEqual(cls.live_episodes, 8)   # never reached: the cap

    def test_interleaved_replay(self):
        cls, _ = self._cls(period=100, repeats=3, interleave=2)
        cls.observe(torch.rand(1, 49 * 8), torch.tensor([1]))   # buffer empty during the first exposure's repeats
        self.assertEqual(cls.replay_episodes, 0)
        cls.observe(torch.rand(1, 49 * 8), torch.tensor([2]))
        self.assertEqual(cls.replay_episodes, 2 * 2)             # before repeats 2 and 3

    def test_stm_delay_is_the_bare_ltm_until_online(self):
        torch.manual_seed(1)
        xs, ys = torch.rand(8, 49 * 8), torch.randint(0, 10, (8,))
        cls, _ = self._cls(period=2, repeats=2, stm_delay=5, reset_on_sleep=True)
        net2, _ = make_stm(steps=2, history=2)   # the same initial LTM weights (make_stm seeds)
        buf2 = PriorityBuffer(50, part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long)))
        bare = BufferedReplayLTM(net2, lr=0.01, buffer=buf2, batch=4, period=2)
        for i in range(5):
            self.assertFalse(cls.online)
            torch.testing.assert_close(cls.predict(xs), bare.predict(xs))   # offline: the unbiased LTM
            cls.observe(xs[i:i + 1], ys[i:i + 1])
            bare.observe(xs[i:i + 1], ys[i:i + 1])
        self.assertEqual(cls.live_episodes + cls.replay_episodes, 0)
        self.assertEqual(cls.resets, 0)
        self.assertEqual(cls.ltm.updates, bare.updates)
        torch.testing.assert_close(cls.ltm.predict(xs), bare.predict(xs))  # identical LTM training
        self.assertTrue(cls.online)
        cls.observe(xs[5:6], ys[5:6])
        self.assertEqual(cls.live_episodes, 2)

    def test_live_ltm_trains_on_the_live_sample(self):
        net, _ = make_stm()
        buffer = PriorityBuffer(50, part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long)))
        ltm = BufferedReplayLTM(net, lr=0.1, buffer=buffer, batch=2, period=1, live=True)
        x, y = torch.rand(1, 49 * 8), torch.tensor([7])
        before = torch.softmax(ltm.predict(x), 1)[0, 7]
        for _ in range(20):
            ltm.observe(x, y)
        self.assertEqual(ltm.updates, 20)
        self.assertGreater(float(torch.softmax(ltm.predict(x), 1)[0, 7]), float(before))



class TestWave8(unittest.TestCase):
    """Wave 8 (2 Nov 2026): log-probability and logit-margin rewards, group-normalised advantage, the stream
    without replacement."""

    def test_log_accuracy_and_margin_rewards(self):
        logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 50.0, 0.0]])
        y = torch.tensor([0, 0])
        _, stm = make_stm(reward_type="log-accuracy")
        s = stm.model.step_score(logits, y)
        torch.testing.assert_close(s[0], torch.log_softmax(logits[0], 0)[0])
        self.assertAlmostEqual(float(s[1]), MnistModel.LOG_P_FLOOR, places=5)    # clipped
        _, stm = make_stm(reward_type="margin")
        s = stm.model.step_score(logits, y)
        torch.testing.assert_close(s, torch.tensor([2.0, -MnistModel.MARGIN_CLIP]))

    def test_group_update(self):
        net, stm = make_stm(reward_type="accuracy")
        x = torch.randn(1, 49 * 8)
        y = torch.tensor([3])
        before = [p.detach().clone() for p in stm.model.get_trainable_parameters()]
        group = [stm.episode(x, y, learn=True, defer=True)["deferred"] for _ in range(4)]
        for p, b in zip(stm.model.get_trainable_parameters(), before):   # deferring does not update
            self.assertTrue(torch.equal(p.detach(), b))
        stm.episode(torch.randn(1, 49 * 8), torch.tensor([1]), learn=True)  # an interleaved update in between
        stm.group_update(group)
        self.assertIn("group_return_std", stm.last_update)
        changed = any(not torch.equal(p.detach(), b) for p, b in zip(stm.model.get_trainable_parameters(), before))
        self.assertTrue(changed)
        self.assertAlmostEqual(stm.last_update["advantage"], 0.0, places=5)   # zero mean within the group

    def test_stream_without_replacement(self):
        import argparse
        from single_stream.stm_frozen import stream_order
        yt = torch.tensor([9] * 16 + [0] * 1000)
        args = argparse.Namespace(seed=0, stream_seed=None, episodes=400, new_fraction=0.25, new_digit=9,
                                  new_order="shuffle")
        o = stream_order(args, yt)
        nines = o[yt[o] == 9].tolist()
        self.assertEqual(len(set(nines[:16])), 16)         # every slot a new image until all are shown
        self.assertEqual(len(set(nines[16:32])), 16)        # then a reshuffled pass
        args.stream_seed = 5
        self.assertFalse(torch.equal(stream_order(args, yt), o))
        args.seed, args.stream_seed = 3, 0                  # the stream depends on the stream seed only
        self.assertTrue(torch.equal(stream_order(args, yt), o))


class TestExactSpeedups(unittest.TestCase):
    """Dave 25 Nov 2026: the RL STM speed-ups must not change results."""

    def test_single_ensemble_fast_path_selects_the_two_pass_cells(self):
        torch.manual_seed(0)
        enc = SparseDistributedEncoder(input_key_size=30, memory_size=400, sparsity=16, device=torch.device("cpu"))
        x = torch.randn(64, 30)
        scores = (x @ enc.input_projection.T).view(64, 1, 400)
        first = torch.topk(scores, 16, dim=2).indices.reshape(64, -1)     # the two-pass algorithm, written out
        mask = torch.zeros(64, 400, dtype=torch.bool).scatter_(1, first, True)
        combined = scores.masked_fill(~mask.unsqueeze(1), float("-inf")).max(dim=1).values
        two_pass = torch.topk(combined, 16, dim=1).indices
        self.assertTrue(torch.equal(enc.encode(x), two_pass))

    def test_cached_cliques_equal_a_fresh_encode_of_every_step_key(self):
        _, stm = make_stm(steps=4, history=4)
        captured = {}
        stm.model.recruit = lambda ka, aa, kc, ac: captured.update(ka=ka, aa=aa, kc=kc, ac=ac) or 0
        stm.episode(torch.randn(3, 49, 8), torch.tensor([1, 2, 3]), learn=True)
        for keys, active, model in (("ka", "aa", stm.model.model_actor), ("kc", "ac", stm.model.model_critic)):
            self.assertEqual(len(captured[keys]), 4)
            for k, a in zip(captured[keys], captured[active]):
                self.assertTrue(torch.equal(captured[keys][0], k))   # the key is fixed for the episode
                self.assertTrue(torch.equal(model.encode(k), a))     # and the cached clique is its encoding


class TestMomentumActive(unittest.TestCase):
    """Dave 25 Nov 2026: SGD momentum only on the episode's active cells (RLSTM momentum_active)."""

    def test_all_cells_active_is_plain_sgd_bitwise(self):
        _, a = make_stm()
        b = copy.deepcopy(a)
        H = a.model.config.model_hidden_size
        params_a, params_b = a.model.get_trainable_parameters(), b.model.get_trainable_parameters()
        for step in range(3):
            torch.manual_seed(step)
            for pa, pb in zip(params_a, params_b):
                pa.grad = torch.randn_like(pa)
                pb.grad = pa.grad.clone()
            a.opt.step()
            b._step_active(torch.arange(H), torch.arange(H))
        for pa, pb in zip(params_a, params_b):
            self.assertTrue(torch.equal(pa, pb))

    def test_inactive_cells_keep_their_weights(self):
        x1, x2 = torch.randn(1, 49 * 8), torch.randn(1, 49 * 8)
        y = torch.tensor([3])
        moved = {}
        for flag in (False, True):
            _, stm = make_stm()
            stm.momentum_active = flag
            enc = stm.model.model_actor
            stm.episode(x1, y, learn=True)
            r1 = stm.episode(x1, y)["active_actor"][0][0]
            r2 = stm.episode(x2, y)["active_actor"][0][0]
            old = sorted(set(r1.tolist()) - set(r2.tolist()))
            self.assertTrue(old)
            w = enc.get_model(0).layers[0].weight
            before = w[old].clone()
            stm.episode(x2, y, learn=True)     # x2's clique learns; x1's other cells carry only momentum
            moved[flag] = not torch.equal(w[old], before)
        self.assertTrue(moved[False])           # plain momentum keeps moving them
        self.assertFalse(moved[True])           # momentum_active freezes them


if __name__ == "__main__":
    unittest.main()


class TestRewardTask(unittest.TestCase):
    """The sparse-reward task (Dave 1 Dec 2026): reward-only LTM storage, zero-return STM episodes, unrewarded store."""

    X = 49 * 8

    def _ltm(self, net, period=4):
        buffer = PriorityBuffer(50, part_specs(torch.rand(1, self.X), torch.zeros(1, dtype=torch.long)))
        return BufferedReplayLTM(net, lr=0.01, buffer=buffer, batch=4, period=period)

    def test_ltm_stores_only_rewarded_and_keeps_its_sleep_period(self):
        net, _ = make_stm()
        ltm = self._ltm(net)
        gen = torch.Generator().manual_seed(0)
        rewards = [1, 0, 0, 1, 0, 0, 0, 0]
        for r in rewards:
            a, got = ltm.observe_reward(torch.rand(1, self.X), lambda act, r=r: r, gen)
            self.assertEqual(got, r)
        self.assertEqual(ltm.buffer.written, 2)
        self.assertEqual(ltm.updates, 2 * ltm.steps)  # sleeps after exposures 4 and 8, rewarded or not

    def test_stored_label_is_the_rewarded_action(self):
        net, _ = make_stm()
        ltm = self._ltm(net)
        gen = torch.Generator().manual_seed(1)
        a, _ = ltm.observe_reward(torch.rand(1, self.X), lambda act: 1, gen)
        (_, by), _ = ltm.buffer.sample(1)
        self.assertEqual(int(by[0]), int(a[0]))

    def test_er_trains_on_the_live_sample_only_when_rewarded(self):
        """ER under sparse reward (Dave 10 Dec 2026): a rewarded live sample joins its update's batch, labelled with the
        answer; an unrewarded one does not."""
        net, _ = make_stm()
        buffer = PriorityBuffer(50, part_specs(torch.rand(1, self.X), torch.zeros(1, dtype=torch.long)))
        ltm = BufferedReplayLTM(net, lr=0.01, buffer=buffer, batch=3, period=1, live=True)
        gen = torch.Generator().manual_seed(0)
        seen = []
        orig = ltm._replay_step
        ltm._replay_step = lambda live=None: (seen.append(live), orig(live))[1]
        ltm.observe_reward(torch.rand(1, self.X), lambda act: 1, gen)
        a, _ = ltm.observe_reward(torch.rand(1, self.X), lambda act: 1, gen)
        self.assertIsNotNone(seen[-1])
        self.assertEqual(int(seen[-1][1][0]), int(a[0]))
        ltm.observe_reward(torch.rand(1, self.X), lambda act: 0, gen)
        self.assertIsNone(seen[-1])

    def test_penalty_is_not_a_reward_for_the_ltm(self):
        """3-way sparse reward (Dave 17 Dec 2026): -1 gives no label, so the LTM stores nothing for it."""
        net, _ = make_stm()
        ltm = self._ltm(net)
        gen = torch.Generator().manual_seed(0)
        for r in (-1, -1, 1, 0):
            ltm.observe_reward(torch.rand(1, self.X), lambda act, r=r: r, gen)
        self.assertEqual(ltm.buffer.written, 1)

    def test_rl_stm_thinks_away_from_a_penalised_answer(self):
        net, stm = make_stm(steps=2, history=2)
        spec = part_specs(torch.rand(1, self.X), torch.zeros(1, dtype=torch.long))
        ltm = BufferedReplayLTM(net, lr=0.01, buffer=PriorityBuffer(50, spec), batch=4, period=100)
        cls = CLSModel(ltm, stm, repeats=8, block=4, stop_p=0.999, patience=0)
        cls.enable_reward_task(RingBuffer(20, spec, seed=0), store_p=0.0, seed=0)
        cls.learn_zeros = False
        cls.stm_delay = 0
        gen = torch.Generator().manual_seed(0)
        x = torch.rand(1, self.X)
        cls.observe_reward(x, lambda act: -1, gen)
        self.assertEqual(cls.live_episodes, 0)                      # learn_penalty off: -1 is ignored
        cls.learn_penalty = True
        cls.observe_reward(x, lambda act: -1, gen)
        self.assertEqual(cls.live_episodes, 8)                      # thinks away (stop_p unreachable: the cap)
        self.assertEqual(ltm.buffer.written, 0)                     # and the LTM stores nothing

    def test_avoid_score_is_one_minus_p(self):
        net, stm = make_stm(steps=2, history=2)
        logits = torch.tensor([[2.0, 0.0, -1.0]])
        stm.model.config.reward_type = "accuracy"
        q = stm.model.avoid_score(logits, torch.tensor([0]))
        self.assertAlmostEqual(float(q), float(1 - torch.softmax(logits, 1)[0, 0]), places=6)

    def test_zero_for_updates_only_when_the_answer_repeats(self):
        torch.manual_seed(0)
        net, stm = make_stm(steps=2, history=2)
        x = torch.rand(1, self.X)
        kept = skipped = 0
        for s in range(40):
            before = [p.detach().clone() for p in stm.model.get_trainable_parameters()]
            res = stm.episode(x, learn=True, zero_for=torch.tensor([3]), generator=torch.Generator().manual_seed(s))
            moved = any(not torch.equal(b, p) for b, p in zip(before, stm.model.get_trainable_parameters()))
            self.assertEqual(moved, res["kept"])
            if res["kept"]:
                kept += 1
                torch.testing.assert_close(res["rewards"], torch.zeros(2, 1))
            else:
                skipped += 1
        self.assertGreater(skipped, 0)  # 10 classes: the drawn answer is mostly not 3

    def test_zero_for_needs_one_unlabelled_sample(self):
        _, stm = make_stm()
        with self.assertRaises(ValueError):
            stm.episode(torch.rand(2, self.X), learn=True, zero_for=torch.tensor([0, 1]))
        with self.assertRaises(ValueError):
            stm.episode(torch.rand(1, self.X), torch.tensor([0]), learn=True, zero_for=torch.tensor([0]))

    def test_cls_reward_task(self):
        net, stm = make_stm(steps=2, history=2)
        ltm = self._ltm(net, period=4)
        cls = CLSModel(ltm, stm, repeats=2, interleave=1)
        ring = RingBuffer(20, part_specs(torch.rand(1, self.X), torch.zeros(1, dtype=torch.long)), seed=0)
        cls.enable_reward_task(ring, store_p=1.0, seed=0)
        gen = torch.Generator().manual_seed(0)
        rewards = [0, 1, 0, 0, 1, 0, 0, 0]
        for r in rewards:
            cls.observe_reward(torch.rand(1, self.X), lambda act, r=r: r, gen)
        self.assertEqual(ltm.buffer.written, 2)   # the LTM stores only the rewarded samples
        self.assertEqual(ring.written, 6)          # store_p 1: every unrewarded one kept for the STM
        self.assertEqual(cls.ltm.updates, 2 * ltm.steps)
        # rewarded: 2 live repeats each, with 1 interleaved replay between them; unrewarded: one episode each
        self.assertEqual(cls.live_episodes, 2 * 2 + 6)
        self.assertEqual(cls.replay_episodes, 2)

    def test_cls_store_p_zero_keeps_nothing_and_replay_uses_ltm_buffer(self):
        net, stm = make_stm(steps=2, history=2)
        cls = CLSModel(self._ltm(net), stm, repeats=2, interleave=2)
        ring = RingBuffer(20, part_specs(torch.rand(1, self.X), torch.zeros(1, dtype=torch.long)), seed=0)
        cls.enable_reward_task(ring, store_p=0.0, seed=0)
        gen = torch.Generator().manual_seed(0)
        for r in [1, 0, 1]:
            cls.observe_reward(torch.rand(1, self.X), lambda act, r=r: r, gen)
        self.assertEqual(ring.written, 0)
        # the first rewarded sample thinks with both stores empty (its replays are skipped); the second has 2
        self.assertEqual(cls.replay_episodes, 2)


class TestEligibilityTrace(unittest.TestCase):

    def test_credits_previous_unused_samples_once(self):
        from single_stream.models import EligibilityTrace
        tr = EligibilityTrace(2, [1.0, 1.0], seed=0)
        xs = [torch.full((1, 3), float(i)) for i in range(6)]
        self.assertEqual(tr.step(xs[0], 0, None), [])
        self.assertEqual(tr.step(xs[1], 0, None), [])
        out = tr.step(xs[2], 1, torch.tensor([1]))          # credits 1 and 0
        self.assertEqual([float(x[0, 0]) for x, _ in out], [1.0, 0.0])
        self.assertTrue(all(int(y[0]) == 1 for _, y in out))
        out = tr.step(xs[3], 1, torch.tensor([0]))          # 2 was rewarded, 1 already credited: nothing
        self.assertEqual(out, [])
        tr.step(xs[4], 0, None)
        out = tr.step(xs[5], 1, torch.tensor([0]))          # 4 credited; 3 was rewarded
        self.assertEqual([float(x[0, 0]) for x, _ in out], [4.0])
        self.assertEqual(tr.credited, 3)

    def test_weights_are_credit_probabilities(self):
        from single_stream.models import EligibilityTrace
        tr = EligibilityTrace(2, [1.0, 0.0], seed=0)
        tr.step(torch.zeros(1, 3), 0, None); tr.step(torch.ones(1, 3), 0, None)
        out = tr.step(torch.ones(1, 3) * 2, 1, torch.tensor([1]))
        self.assertEqual([float(x[0, 0]) for x, _ in out], [1.0])  # lag 2 has weight 0

    def _ltm(self, net):
        buffer = PriorityBuffer(50, part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long)))
        return BufferedReplayLTM(net, lr=0.01, buffer=buffer, batch=4, period=4)

    def test_ltm_alone_stores_credited_samples(self):
        from single_stream.models import EligibilityTrace
        net, _ = make_stm()
        ltm = self._ltm(net)
        ltm.elig = EligibilityTrace(2, [1.0, 1.0], seed=0)
        gen = torch.Generator().manual_seed(0)
        for r in [0, 0, 1, 0]:
            ltm.observe_reward(torch.rand(1, 49 * 8), lambda act, r=r: r, gen)
        self.assertEqual(ltm.buffer.written, 1 + 2)

    def test_cls_trace_targets(self):
        from single_stream.models import EligibilityTrace
        for to, ltm_writes, extra_live in (("stm", 1, 2), ("ltm", 3, 0), ("both", 3, 2)):
            net, stm = make_stm(steps=2, history=2)
            cls = CLSModel(self._ltm(net), stm, repeats=2, interleave=0)
            cls.enable_reward_task(RingBuffer(20, part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long)),
                                              seed=0), store_p=0.0, seed=0)
            cls.enable_trace(EligibilityTrace(2, [1.0, 1.0], seed=0), to)
            gen = torch.Generator().manual_seed(0)
            for r in [0, 0, 1]:
                cls.observe_reward(torch.rand(1, 49 * 8), lambda act, r=r: r, gen)
            self.assertEqual(cls.ltm.buffer.written, ltm_writes, msg=to)
            # 2 unrewarded single episodes + the rewarded sample's 2 repeats + 2 repeats for each credited sample (STM)
            self.assertEqual(cls.live_episodes, 2 + 2 + 2 * extra_live, msg=to)


class TestWhitenConditioning(unittest.TestCase):

    def test_whiten_shrinkage(self):
        from util.input_conditioner import InputConditioner
        torch.manual_seed(0)
        x = torch.randn(2000, 6) @ torch.tensor([[3.0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0],
                                                 [0, 0, 0, .1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]) + 5.0
        c = InputConditioner([6], "whiten", burnin_samples=0, whiten_lambda=1e-6)
        torch.testing.assert_close(c(x), x)  # before a fit: the identity
        c.fit(x)
        y = c(x)
        torch.testing.assert_close(y.mean(0), torch.zeros(6), atol=1e-4, rtol=0)
        torch.testing.assert_close(torch.cov(y.T), torch.eye(6), atol=0.02, rtol=0)  # fully whitened
        big = InputConditioner([6], "whiten", burnin_samples=0, whiten_lambda=1e4)
        big.fit(x)
        z = big(x)
        cz = torch.corrcoef(z.T)
        cx = torch.corrcoef(x.T)
        torch.testing.assert_close(cz, cx, atol=1e-3, rtol=0)  # large shrinkage: a scaled centring, correlations kept
        self.assertFalse(c.update(x))  # no online statistics

    def test_cls_fits_on_online_and_after_reset(self):
        net, stm = make_stm(steps=2, history=2, input_conditioning="whiten")
        buffer = PriorityBuffer(50, part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long)))
        ltm = BufferedReplayLTM(net, lr=0.01, buffer=buffer, batch=4, period=4)
        initial = copy.deepcopy(stm.model)
        factory = lambda: RLSTM(net, copy.deepcopy(initial), steps=2)
        cls = CLSModel(ltm, stm, repeats=1, reset_on_sleep=True, stm_factory=factory, stm_delay=3)
        for i in range(3):
            cls.observe(torch.rand(1, 49 * 8), torch.tensor([i % 10]))
        self.assertEqual(cls.key_fits, 0)
        cls.predict(torch.rand(2, 49 * 8))          # first online use: fitted on the LTM's buffer
        self.assertEqual(cls.key_fits, 1)
        w = cls.stm.model.input_conditioner_first.whiten_matrix.clone()
        self.assertFalse(torch.equal(w, torch.eye(len(w))))
        for i in range(6):                            # sleeps at exposures 4 and 8 reset the STM: refitted each time
            cls.observe(torch.rand(1, 49 * 8), torch.tensor([i % 10]))
        self.assertEqual(cls.resets, 2)
        self.assertEqual(cls.key_fits, 3)
        self.assertFalse(torch.equal(cls.stm.model.input_conditioner_first.whiten_matrix, torch.eye(len(w))))


class TestPairedSTM(unittest.TestCase):
    """Paired STM (Dave 4 Dec 2026): a context image is biased with the current one and observed by the STM."""

    X = 49 * 8

    def test_observation_and_context_effect(self):
        net, stm = make_stm(steps=2, history=2, context_images=1)
        m = stm.model
        self.assertEqual(m.observation_size, 2 * net.d_model + m.bias_size + 2 * 10)
        x, p1, p2 = torch.rand(1, self.X), torch.rand(1, self.X), torch.rand(1, self.X)
        torch.manual_seed(0); a = stm.episode(x, prev=p1)["logits"]
        torch.manual_seed(0); b = stm.episode(x, prev=p1)["logits"]
        torch.manual_seed(0); c = stm.episode(x, prev=p2)["logits"]
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a[0], c[0])           # step 0: the current image's unbiased output
        self.assertFalse(torch.allclose(a[-1], c[-1]))  # the context changes the policy's bias
        stm.episode(x, torch.tensor([3]), learn=True, prev=p1)  # learning runs
        stm.episode(x, learn=True, zero_for=torch.tensor([3]), generator=torch.Generator().manual_seed(1), prev=p1)

    def test_cls_reward_task_paired(self):
        net, stm = make_stm(steps=2, history=2, context_images=1)
        spec = part_specs(torch.rand(1, self.X), torch.zeros(1, dtype=torch.long), torch.rand(1, self.X))
        ltm = BufferedReplayLTM(net, lr=0.01, buffer=PriorityBuffer(50, spec), batch=4, period=4)
        ltm.store_prev = True
        cls = CLSModel(ltm, stm, repeats=2, interleave=1)
        cls.enable_reward_task(RingBuffer(20, spec, seed=0), store_p=1.0, seed=0)
        gen = torch.Generator().manual_seed(0)
        xs = [torch.full((1, self.X), float(i) / 10) for i in range(6)]
        for x, r in zip(xs, [0, 1, 0, 1, 0, 0]):
            cls.observe_reward(x, lambda act, r=r: r, gen)
        self.assertEqual(ltm.buffer.written, 2)
        # stored predecessors: the rewarded samples 1 and 3 have contexts 0 and 2
        parts, _ = ltm.buffer.sample(2)
        pairs = {round(float(x[0]), 2): round(float(p[0]), 2) for x, p in zip(parts[0], parts[2])}
        self.assertEqual(pairs, {0.1: 0.0, 0.3: 0.2})
        self.assertEqual(cls.unrewarded.written, 4)
        cls.predict(torch.rand(3, self.X), prev=torch.rand(3, self.X))


class TestFreezeSharedAndContextKey(unittest.TestCase):

    def test_freeze_shared_keeps_shared_actor_params(self):
        net, _ = make_stm(steps=2, history=2)
        config = MnistModelConfig(encoder_sparsity=16, history_size=2, model_hidden_size=200, num_classes=10)
        stm = RLSTM(net, MnistModel(config, encoded_size=net.d_model, bias_size=net.bias_size), steps=2,
                    freeze_shared=True)
        shared = [p.detach().clone() for p in stm.param_groups["actor_shared"]]
        hidden = [p.detach().clone() for p in stm.param_groups["actor_hidden"]]
        for i in range(3):
            stm.episode(torch.rand(1, 49 * 8), torch.tensor([i]), learn=True)
        for a, b in zip(shared, stm.param_groups["actor_shared"]):
            torch.testing.assert_close(a, b)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(hidden, stm.param_groups["actor_hidden"])))

    def test_context_key_weight_zero_ignores_the_context_in_the_clique(self):
        net, stm = make_stm(steps=2, history=2, context_images=1, mask_key_context_weight=0.0)
        x = torch.rand(1, 49 * 8)
        a = stm.episode(x, prev=torch.rand(1, 49 * 8))["active_actor"][0]
        b = stm.episode(x, prev=torch.rand(1, 49 * 8))["active_actor"][0]
        torch.testing.assert_close(a, b)
        net2, stm2 = make_stm(steps=2, history=2, context_images=1)
        a2 = stm2.episode(x, prev=torch.rand(1, 49 * 8))["active_actor"][0]
        b2 = stm2.episode(x, prev=torch.rand(1, 49 * 8))["active_actor"][0]
        self.assertFalse(torch.equal(a2, b2))


class TestTokenKey(unittest.TestCase):
    """mask_key_source tokens (Dave 4 Dec 2026): the clique address is the frozen input tokens, not LTM features."""

    def test_clique_depends_on_tokens_not_on_ltm(self):
        net, stm = make_stm(steps=2, history=2, mask_key_source="tokens", token_key_size=8)
        x = torch.rand(3, 49 * 8)
        a = stm.episode(x)["active_actor"][0]
        torch.testing.assert_close(a, stm.model.token_cliques(stm.token_key(x))[0])
        with torch.no_grad():                         # change the LTM: the address stays the same
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.5)
        torch.testing.assert_close(stm.episode(x)["active_actor"][0], a)
        stm.episode(x[:1], torch.tensor([2]), learn=True)  # learning runs

    def test_cls_fits_token_whitening(self):
        net, stm = make_stm(steps=2, history=2, mask_key_source="tokens", token_key_size=8,
                            input_conditioning="whiten")
        buffer = PriorityBuffer(50, part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long)))
        ltm = BufferedReplayLTM(net, lr=0.01, buffer=buffer, batch=4, period=4)
        cls = CLSModel(ltm, stm, repeats=1, stm_delay=3)
        for i in range(3):
            cls.observe(torch.rand(1, 49 * 8), torch.tensor([i % 10]))
        cls.predict(torch.rand(2, 49 * 8))
        self.assertEqual(cls.key_fits, 1)
        w = cls.stm.model.token_conditioner.whiten_matrix
        self.assertFalse(torch.equal(w, torch.eye(len(w))))


class TestNoUnrewardedLearning(unittest.TestCase):

    def test_learn_zeros_off(self):
        net, stm = make_stm(steps=2, history=2)
        spec = part_specs(torch.rand(1, 49 * 8), torch.zeros(1, dtype=torch.long))
        ltm = BufferedReplayLTM(net, lr=0.01, buffer=PriorityBuffer(50, spec), batch=4, period=4)
        cls = CLSModel(ltm, stm, repeats=2)
        cls.enable_reward_task(RingBuffer(20, spec, seed=0), store_p=1.0, seed=0)
        cls.learn_zeros = False
        gen = torch.Generator().manual_seed(0)
        for r in [0, 0, 1, 0]:
            cls.observe_reward(torch.rand(1, 49 * 8), lambda act, r=r: r, gen)
        self.assertEqual(cls.unrewarded.written, 0)
        self.assertEqual(cls.live_episodes, 2)  # only the rewarded sample's repeats


class TestCueWindow(unittest.TestCase):
    """Cue-delay task (Dave 7 Dec 2026): the STM sees the last K steps' frozen final encodings."""

    X = 49 * 8

    def _cls(self, k):
        net, stm = make_stm(steps=2, history=2, context_images=k)
        spec = part_specs(torch.rand(1, self.X), torch.zeros(1, dtype=torch.long))
        ltm = BufferedReplayLTM(net, lr=0.01, buffer=PriorityBuffer(50, spec), batch=4, period=4)
        cls = CLSModel(ltm, stm, repeats=2)
        cls.enable_window(k)
        return cls, net

    def test_window_holds_the_final_encodings(self):
        cls, net = self._cls(2)
        gen = torch.Generator().manual_seed(0)
        size = net.d_model + 10
        self.assertEqual(cls.window_vector().shape, (1, 2 * size))
        self.assertTrue(torch.equal(cls.window_vector(), torch.zeros(1, 2 * size)))
        x1, x2, x3 = (torch.rand(1, self.X) for _ in range(3))
        cls.observe_cue(x1, lambda a: 0, gen)
        e1 = cls.enc_window[0].clone()
        cls.observe_cue(x2, lambda a: 0, gen)
        torch.testing.assert_close(cls.window_vector()[:, size:], e1)   # x1's encoding moved back, frozen
        cls.observe_cue(x3, lambda a: 1, gen)                            # rewarded: thinking runs
        self.assertEqual(len(cls.enc_window), 2)
        self.assertEqual(cls.live_episodes, 2)
        self.assertEqual(cls.ltm.buffer.written, 0)                      # the LTM is frozen: nothing stored
        self.assertEqual(cls.ltm.updates, 0)

    def test_no_window(self):
        cls, _ = self._cls(0)
        self.assertIsNone(cls.window_vector())
        cls.observe_cue(torch.rand(1, self.X), lambda a: 1, torch.Generator().manual_seed(0))

    def test_td_chain_updates_one_step_late(self):
        """v2: each step's sampled episode is updated when the next step has run, toward r + gamma * V(next)."""
        cls, net = self._cls(2)
        cls.enable_td(0.9, label_learning=False)
        gen = torch.Generator().manual_seed(0)
        cls.observe_cue_td(torch.rand(1, self.X), lambda a: 1, gen)
        self.assertEqual(len(cls.td_stats), 0)                          # nothing to update yet
        self.assertEqual(len(cls.td_pending), 1)
        before = [p.detach().clone() for p in cls.stm.model.get_trainable_parameters()]
        captured = {}
        orig = cls.stm.td_update
        cls.stm.td_update = lambda d, ret: (captured.setdefault("ret", ret), orig(d, ret))[1]
        cls.observe_cue_td(torch.rand(1, self.X), lambda a: 0, gen)
        cls.stm.td_update = orig
        ret = captured["ret"]
        self.assertEqual(ret.shape, (2, 1))
        torch.testing.assert_close(ret[0], ret[1])                       # the same target at every thinking step
        after = list(cls.stm.model.get_trainable_parameters())
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, after)))  # the STM learnt
        self.assertEqual(cls.live_episodes, 0)                           # no label learning
        self.assertEqual(cls.ltm.updates, 0)

    def test_td_return_value(self):
        cls, _ = self._cls(1)
        cls.enable_td(0.5)
        gen = torch.Generator().manual_seed(0)
        cls.observe_cue_td(torch.rand(1, self.X), lambda a: 1, gen)
        pending = cls.td_pending
        seen = {}
        orig = cls.stm.episode
        def spy(*a, **k):
            r = orig(*a, **k); seen["v0"] = float(r["values"][0, 0]); return r
        cls.stm.episode = spy
        got = {}
        cls.stm.td_update = lambda d, ret: got.setdefault("ret", ret)
        cls.observe_cue_td(torch.rand(1, self.X), lambda a: 0, gen)
        torch.testing.assert_close(got["ret"], torch.full((2, 1), 1.0 + 0.5 * seen["v0"]))
        self.assertEqual(cls.live_episodes, 2)                           # step 1 rewarded: label learning kept

    def test_lambda_return(self):
        G = CLSModel.lambda_return
        self.assertAlmostEqual(G([1.0], [0.5], 0.9, 0.3), 1.0 + 0.9 * 0.5)       # one step: plain TD
        r, v, g, l = [0.0, 0.0, 1.0], [0.2, 0.4, 0.6], 0.9, 0.5
        g2 = 1.0 + g * 0.6
        g1 = 0.0 + g * ((1 - l) * 0.4 + l * g2)
        g0 = 0.0 + g * ((1 - l) * 0.2 + l * g1)
        self.assertAlmostEqual(G(r, v, g, l), g0)
        self.assertAlmostEqual(G(r, v, g, 1.0), g ** 2 * 1.0 + g ** 3 * 0.6)      # λ 1: Monte Carlo + final bootstrap
        self.assertAlmostEqual(G(r, v, g, 0.0), g * 0.2)                          # λ 0: one-step TD

    def test_td_horizon_delays_the_update(self):
        cls, _ = self._cls(2)
        cls.enable_td(0.9, label_learning=False, lam=0.8, horizon=3)
        gen = torch.Generator().manual_seed(0)
        targets = []
        orig = cls.stm.td_update
        cls.stm.td_update = lambda d, ret: (targets.append(ret), orig(d, ret))[1]
        for r in (0, 0, 1, 0):
            cls.observe_cue_td(torch.rand(1, self.X), lambda a, r=r: r, gen)
        self.assertEqual(len(targets), 1)                                # first update after N + 1 steps
        self.assertEqual(len(cls.td_pending), 3)

    def test_rollout_regenerates_the_window(self):
        """v3: a rollout re-simulates a sequence in a batch; burn-in images are not collected."""
        net, stm = make_stm(steps=2, history=2, context_images=2)
        xs = [torch.rand(1, self.X) for _ in range(5)]
        steps, logits = stm.rollout(xs, 2, rollouts=3, burn_in=2)
        self.assertEqual(len(steps), 3)                                    # 5 images - 2 burn-in
        self.assertEqual(logits.shape, (3, 10))
        self.assertEqual(len(steps[0][0]), 2)                              # thinking steps per image
        self.assertEqual(steps[0][0][0].shape[0], 3)                       # batch of rollouts
        self.assertFalse(torch.allclose(steps[-1][3][0][0], steps[-1][3][0][1]))  # sampled independently
        # the window of image 3 holds image 2's encoding, not zeros
        size = stm.encoding_size()
        win = steps[0][0][0][:, -2 * size:]                                # the observation's window part (history end)
        self.assertGreater(float(win.abs().sum()), 0.0)

    def test_rollout_update_group_advantage(self):
        net, stm = make_stm(steps=2, history=2, context_images=1)
        xs = [torch.rand(1, self.X) for _ in range(3)]
        steps, _ = stm.rollout(xs, 1, rollouts=4)
        S = 3 * 2
        before = [p.detach().clone() for p in stm.model.get_trainable_parameters()]
        st = stm.rollout_update(steps, torch.tensor([0.0, 1.0, 2.0, 0.5]).repeat(S, 1))
        self.assertGreater(st["advantage_abs"], 0.0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in
                            zip(before, stm.model.get_trainable_parameters())))
        st = stm.rollout_update(steps, torch.zeros(S, 4), keep=torch.tensor([True, False, True, False]))
        self.assertEqual(st["advantage_abs"], 0.0)                         # equal returns: critic only
        st = stm.rollout_update(steps, torch.zeros(S, 4), keep=torch.tensor([True, False, False, False]))
        self.assertEqual(st["advantage_abs"], 0.0)

    def test_episodic_mode_learns_on_reward_only(self):
        cls, _ = self._cls(2)
        cls.enable_episodic(length=4, rollouts=3, groups=2, burn_in=1, unrewarded_rate=0.0, seed=0)
        gen = torch.Generator().manual_seed(0)
        for r in (0, 1, 0, 0):                                             # the reward at step 2 comes before 4 images are held
            cls.observe_cue_episodic(torch.rand(1, self.X), lambda a, r=r: r, gen)
        self.assertEqual(len(cls.ep_buffer), 0)
        cls.observe_cue_episodic(torch.rand(1, self.X), lambda a: 1, gen)
        self.assertEqual(len(cls.ep_buffer), 1)
        self.assertEqual(len(cls.ep_stats), 2)                             # groups: the new one + 1 random
        self.assertTrue(cls.ep_buffer[0][2])
        self.assertEqual(len(cls.ep_buffer[0][0]), 4)
        self.assertEqual(cls.live_episodes, 0)                             # v1's rule is not used
        self.assertEqual(cls.ltm.updates, 0)
        self.assertEqual(len(cls.enc_window), 2)

    def test_episodic_adaptive_repeats(self):
        cls, _ = self._cls(1)
        cls.enable_episodic(length=2, rollouts=3, groups=1, burn_in=0, unrewarded_rate=0.0, seed=0, stop_p=1.01,
                            max_groups=5)
        gen = torch.Generator().manual_seed(0)
        cls.observe_cue_episodic(torch.rand(1, self.X), lambda a: 0, gen)
        cls.observe_cue_episodic(torch.rand(1, self.X), lambda a: 1, gen)
        self.assertEqual(len(cls.ep_stats), 5)                             # stop_p unreachable: the cap
        cls.ep["stop_p"] = 0.0
        cls.observe_cue_episodic(torch.rand(1, self.X), lambda a: 1, gen)
        self.assertEqual(len(cls.ep_stats), 6)                             # reached at once: one group
        self.assertIsNotNone(cls.ep_stats[-1]["p_label"])

    def test_episodic_answer_epsilon_and_surprise_cap(self):
        cls, _ = self._cls(1)
        cls.enable_episodic(length=2, rollouts=3, groups=1, burn_in=0, unrewarded_rate=0.0, seed=0, stop_p=1.01,
                            max_groups=2, max_groups_surprise=4, answer_epsilon=1.0)
        gen = torch.Generator().manual_seed(0)
        answers, policy = [], []
        for _ in range(40):
            a, _ = cls.observe_cue_episodic(torch.rand(1, self.X), lambda a: 0, gen)
            answers.append(int(a[0])); policy.append(cls.last_policy_answer)
        self.assertGreater(len(set(answers)), 5)                           # epsilon 1: uniform over 10 classes
        self.assertNotEqual(answers, policy)
        n0 = len(cls.ep_stats)
        orig = cls._learn_sequence
        cls._learn_sequence = lambda *a: (orig(*a), 0.1)[1]                # surprising: p(label) .1
        cls.observe_cue_episodic(torch.rand(1, self.X), lambda a: 1, gen)
        self.assertEqual(len(cls.ep_stats) - n0, 4)                        # the surprise cap, not 2

    def test_cue_eval_write_modes(self):
        cls, net = self._cls(1)
        gen = torch.Generator().manual_seed(0)
        x = torch.rand(1, self.X)
        cls.observe_cue_eval(x, gen, "unbiased")
        out = cls.stm._ltm(x, None)
        torch.testing.assert_close(cls.enc_window[0], torch.cat([out["features"], out["logits"]], dim=1))
        before = [p.detach().clone() for p in cls.stm.model.get_trainable_parameters()]
        cls.observe_cue_eval(x, gen, "steered")
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, cls.stm.model.get_trainable_parameters())))
        with self.assertRaises(ValueError):
            cls.observe_cue_eval(x, gen, "other")

    def test_episodic_unrewarded_storage(self):
        cls, _ = self._cls(1)
        cls.enable_episodic(length=2, rollouts=4, groups=1, burn_in=0, unrewarded_rate=1.0, seed=0)
        gen = torch.Generator().manual_seed(0)
        for _ in range(4):
            cls.observe_cue_episodic(torch.rand(1, self.X), lambda a: 0, gen)
        self.assertEqual(len(cls.ep_buffer), 3)
        self.assertFalse(any(e[2] for e in cls.ep_buffer))
        self.assertTrue(all(st["score_mean"] == 0.0 for st in cls.ep_stats))

    def test_window_changes_the_policy_input(self):
        net, stm = make_stm(steps=2, history=2, context_images=1)
        x = torch.rand(1, self.X)
        size = net.d_model + 10
        torch.manual_seed(0); a = stm.episode(x, window=torch.zeros(1, size))["logits"][-1]
        torch.manual_seed(0); b = stm.episode(x, window=torch.rand(1, size) * 5)["logits"][-1]
        self.assertFalse(torch.allclose(a, b))
