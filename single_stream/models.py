"""
Stream models. The task harness treats every model as a black box: it calls observe(x, y) once per stream step
and predict(x) for evaluation. Gradient steps per exposure, replay and any other memory mechanism are internal.
Models never receive group, cluster or task-switch information.
"""
import collections
import contextlib

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class SideRNG:
    """
    The fast learner's own random numbers (--stm-rng separate; Dave 27 Nov 2026: comparable runs per seed). Used as a
    context manager around the STM's or head's work: the global torch RNG is swapped for the side's state on entry
    and back on exit, and `gen` replaces the buffer's generator for the fast learner's replay draws. The LTM's random
    numbers (replay draws, continual-backprop re-initialisation) are then those of the LTM alone at the same seed, so
    every STM variant runs on the same LTM trajectory as the LTM + sleep run, provided it does not change what the LTM
    sees (true for the heads and the RL STM with the LTM's buffer: replays are drawn, not rescored).
    """

    def __init__(self, seed):
        seed = 10_000 + seed  # not the LTM's own streams (torch.manual_seed(seed), the buffer's generator)
        self.gen = torch.Generator().manual_seed(seed)
        self.state = torch.Generator().manual_seed(seed + 1).get_state()

    def __enter__(self):
        self.outer = torch.get_rng_state()
        torch.set_rng_state(self.state)

    def __exit__(self, *exc):
        self.state = torch.get_rng_state()
        torch.set_rng_state(self.outer)


def side_context(side):
    return contextlib.nullcontext() if side is None else side


class StreamModel:

    def observe(self, x, y):
        """Learn from one stream step. Returns the predicted labels made before any update (online accuracy)."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, x):
        """Logits for a batch, with no learning."""
        raise NotImplementedError

    def memory_values(self):
        """Values held by the model (plan.md section 4): parameters plus stored samples, one per number whatever its
        precision; optimizer state not counted."""
        raise NotImplementedError


def param_values(net):
    return sum(p.numel() for p in net.parameters())


def param_bytes(net):
    return sum(p.numel() * p.element_size() for p in net.parameters())


class MLP(nn.Module):
    """Plain ReLU MLP with Kaiming init (Dohare et al. 2024 online permuted MNIST: 3 hidden layers of 2000)."""

    def __init__(self, input_size, widths, num_classes):
        super().__init__()
        sizes = [input_size] + list(widths)
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.out = nn.Linear(sizes[-1], num_classes)
        for layer in list(self.hidden) + [self.out]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        self.acts = []
        for layer in self.hidden:
            x = F.relu(layer(x))
            self.acts.append(x.detach())
        return self.out(x)


class ContinualBackprop:
    """
    Continual backprop (Dohare et al. 2024, Nature; generate-and-test on the hidden units of an MLP). After each
    optimizer step: update each hidden unit's contribution utility, a running average (decay `decay`) of
    |activation| x sum of |outgoing weights|, and its running mean activation; units older than `maturity` steps
    are eligible; a fractional count accumulates at `rate` x (number eligible) per step, and when it reaches 1 the
    eligible units with the lowest bias-corrected utility are replaced: incoming weights re-initialised (Kaiming
    normal, zero bias), the unit's mean contribution folded into the next layer's bias, outgoing weights zeroed,
    utility and age reset. Phase-blind: runs every step, independent of the stream's structure.
    """

    def __init__(self, net, rate=1e-4, decay=0.99, maturity=100):
        self.net = net
        self.rate = rate
        self.decay = decay
        self.maturity = maturity
        sizes = [layer.out_features for layer in net.hidden]
        self.util = [torch.zeros(n) for n in sizes]
        self.mean_act = [torch.zeros(n) for n in sizes]
        self.age = [torch.zeros(n, dtype=torch.long) for n in sizes]
        self.pending = [0.0 for _ in sizes]
        self.replaced = 0

    def _next_layer(self, i):
        layers = list(self.net.hidden) + [self.net.out]
        return layers[i + 1]

    @torch.no_grad()
    def step(self):
        d = self.decay
        for i, layer in enumerate(self.net.hidden):
            nxt = self._next_layer(i)
            act = self.net.acts[i].mean(0)
            contribution = act.abs() * nxt.weight.abs().sum(0)
            self.util[i].mul_(d).add_((1 - d) * contribution)
            self.mean_act[i].mul_(d).add_((1 - d) * act)
            self.age[i] += 1

            eligible = self.age[i] > self.maturity
            n_eligible = int(eligible.sum())
            if n_eligible == 0:
                continue
            self.pending[i] += self.rate * n_eligible
            if self.pending[i] < 1:
                continue
            k = min(int(self.pending[i]), n_eligible)
            self.pending[i] -= k

            correction = 1 - d ** self.age[i].double()
            corrected = (self.util[i] / correction).float()
            corrected[~eligible] = float("inf")
            units = torch.topk(corrected, k, largest=False).indices

            mean = (self.mean_act[i][units] / correction[units].float())
            nxt.bias += nxt.weight[:, units] @ mean
            nxt.weight[:, units] = 0.0
            new_w = torch.empty(k, layer.in_features)
            nn.init.kaiming_normal_(new_w, nonlinearity="relu")
            layer.weight[units] = new_w
            layer.bias[units] = 0.0
            self.util[i][units] = 0.0
            self.mean_act[i][units] = 0.0
            self.age[i][units] = 0
            self.replaced += k


class TransformerContinualBackprop:
    """
    Continual backprop on the feed-forward hidden units of a BiasableTransformer (plasticity stage 2, Dave 17 Nov
    2026), as ContinualBackprop for the MLP: after each optimizer step, each block's GELU units get a contribution
    utility, a running average (decay `decay`) of mean |activation| over the batch and tokens x sum of |outgoing
    weights| (block.mlp[2]); units older than `maturity` steps are eligible; a fractional count accumulates at
    `rate` x (number eligible) per step, and when it reaches 1 the eligible units with the lowest bias-corrected
    utility are replaced: incoming weights and bias re-initialised with nn.Linear's own initialiser (as the network
    was built), the unit's mean contribution folded into mlp[2]'s bias, outgoing weights zeroed, utility and age
    reset. fold=False skips the bias fold (Dave 17 Nov: the folded bias grows without bound at high rates). With AdamW
    (`opt`, set after the model is built) the replaced weights' moments are zeroed too, so the new
    unit starts without the old unit's gradient history. Activations come from a forward hook on each GELU that
    records only in training mode (evaluation and diagnostics leave them alone). Phase-blind: runs every step.
    """

    def __init__(self, net, rate=1e-4, decay=0.99, maturity=100, fold=True):
        self.net = net
        self.rate = rate
        self.decay = decay
        self.maturity = maturity
        self.fold = fold  # False: drop the replaced unit's mean contribution instead of folding it into mlp[2].bias
        self.opt = None
        n = [block.mlp[0].out_features for block in net.blocks]
        self.util = [torch.zeros(k) for k in n]
        self.mean_act = [torch.zeros(k) for k in n]
        self.age = [torch.zeros(k, dtype=torch.long) for k in n]
        self.pending = [0.0 for _ in n]
        self.acts = [None for _ in n]
        self.replaced = 0
        for i, block in enumerate(net.blocks):
            block.mlp[1].register_forward_hook(_ActRecorder(self, i))

    def _zero_moments(self, param, index, dim=0):
        state = self.opt.state.get(param) if self.opt is not None else None
        if not state:
            return
        for key in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
            if key in state and state[key] is not None:
                state[key].index_fill_(dim, index, 0.0)

    @torch.no_grad()
    def step(self):
        d = self.decay
        for i, block in enumerate(self.net.blocks):
            if self.acts[i] is None:
                continue
            inc, out = block.mlp[0], block.mlp[2]
            act = self.acts[i].reshape(-1, self.acts[i].shape[-1]).mean(0)
            contribution = act.abs() * out.weight.abs().sum(0)
            self.util[i].mul_(d).add_((1 - d) * contribution)
            self.mean_act[i].mul_(d).add_((1 - d) * act)
            self.age[i] += 1

            eligible = self.age[i] > self.maturity
            n_eligible = int(eligible.sum())
            if n_eligible == 0:
                continue
            self.pending[i] += self.rate * n_eligible
            if self.pending[i] < 1:
                continue
            k = min(int(self.pending[i]), n_eligible)
            self.pending[i] -= k

            correction = 1 - d ** self.age[i].double()
            corrected = (self.util[i] / correction).float()
            corrected[~eligible] = float("inf")
            units = torch.topk(corrected, k, largest=False).indices

            if self.fold:
                mean = self.mean_act[i][units] / correction[units].float()
                out.bias += out.weight[:, units] @ mean
            out.weight[:, units] = 0.0
            fresh = nn.Linear(inc.in_features, k)
            inc.weight[units] = fresh.weight
            inc.bias[units] = fresh.bias
            self._zero_moments(inc.weight, units)
            self._zero_moments(inc.bias, units)
            self._zero_moments(out.weight, units, dim=1)
            self.util[i][units] = 0.0
            self.mean_act[i][units] = 0.0
            self.age[i][units] = 0
            self.replaced += k


class _ActRecorder:
    """Forward hook for TransformerContinualBackprop (a class, not a closure, so the model still pickles)."""

    def __init__(self, cbp, i):
        self.cbp = cbp
        self.i = i

    def __call__(self, module, inputs, output):
        if module.training:
            self.cbp.acts[self.i] = output.detach()


class ResidualMLP(nn.Module):
    """Pre-LayerNorm residual MLP: a ResNet without the convolutions. LayerNorm, not BatchNorm, because b = 1."""

    def __init__(self, input_size, width, blocks, num_classes, expansion=1):
        super().__init__()
        self.inp = nn.Linear(input_size, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * expansion), nn.ReLU(),
                          nn.Linear(width * expansion, width))
            for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, num_classes)

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = x + block(x)
        return self.out(F.relu(self.norm(x)))


def build_net(name, input_size, num_classes, widths=(2000, 2000, 2000), blocks=3, transformer=None):
    """transformer: BiasableTransformer options (num_tokens, token_size, d_model, heads, mlp_ratio, bias_mode, ...),
    for name "transformer"; `blocks` is its number of blocks."""
    if name == "mlp":
        return MLP(input_size, widths, num_classes)
    if name == "resmlp":
        return ResidualMLP(input_size, widths[0], blocks, num_classes)
    if name == "transformer":
        from model.transformer import BiasableTransformer
        return BiasableTransformer(num_classes=num_classes, blocks=blocks, **(transformer or {}))
    raise ValueError(f"unknown net {name}")


def make_optimizer(name, params, lr, momentum=0.0, weight_decay=0.0):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name}")


class LTMOnly(StreamModel):
    """The LTM trained directly on the stream with SGD, `steps` gradient steps per exposure."""

    def __init__(self, net, lr, steps=1, momentum=0.0, weight_decay=0.0, cbp=None, optimizer="sgd"):
        self.net = net
        self.steps = steps
        self.opt = make_optimizer(optimizer, net.parameters(), lr, momentum, weight_decay)
        self.cbp = cbp  # optional ContinualBackprop, applied after every optimizer step

    def _step(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        if self.cbp is not None:
            self.cbp.step()

    def _train_batch(self, x, y):
        pred = None
        self.net.train()
        for _ in range(self.steps):
            logits = self.net(x)
            if pred is None:
                pred = logits.detach().argmax(1)
            self._step(F.cross_entropy(logits, y))
        return pred

    def observe(self, x, y):
        return self._train_batch(x, y)

    @torch.no_grad()
    def predict(self, x):
        self.net.eval()
        return self.net(x)

    def memory_values(self):
        return param_values(self.net)

    def memory_bytes(self):
        return param_bytes(self.net)


class ReplayLTM(LTMOnly):
    """
    LTM + experience replay: a reservoir buffer of `capacity` samples; each gradient step trains on the current
    sample(s) plus `replay_batch` samples drawn uniformly from the buffer (fresh draw per step).
    """

    def __init__(self, net, lr, capacity, replay_batch, input_shape, steps=1, momentum=0.0, weight_decay=0.0,
                 seed=0, cbp=None):
        super().__init__(net, lr, steps, momentum, weight_decay, cbp)
        self.capacity = capacity
        self.replay_batch = replay_batch
        self.buf_x = torch.zeros((capacity,) + tuple(input_shape))
        self.buf_y = torch.zeros(capacity, dtype=torch.long)
        self.size = 0
        self.seen = 0
        self.gen = torch.Generator().manual_seed(seed)

    def observe(self, x, y):
        pred = None
        self.net.train()
        for _ in range(self.steps):
            bx, by = x, y
            if self.size > 0 and self.replay_batch > 0:
                idx = torch.randint(self.size, (self.replay_batch,), generator=self.gen)
                bx = torch.cat([x, self.buf_x[idx]])
                by = torch.cat([y, self.buf_y[idx]])
            logits = self.net(bx)
            if pred is None:
                pred = logits[:len(x)].detach().argmax(1)
            self._step(F.cross_entropy(logits, by))
        self._reservoir_add(x, y)
        return pred

    def _reservoir_add(self, x, y):
        for i in range(len(x)):
            if self.size < self.capacity:
                slot = self.size
                self.size += 1
            else:
                slot = int(torch.randint(self.seen + 1, (1,), generator=self.gen))
            if slot < self.capacity:
                self.buf_x[slot] = x[i]
                self.buf_y[slot] = y[i]
            self.seen += 1

    def memory_values(self):
        return param_values(self.net) + self.buf_x.numel() + self.buf_y.numel()

    def memory_bytes(self):
        return param_bytes(self.net) + self.buf_x.numel() * self.buf_x.element_size() \
            + self.buf_y.numel() * self.buf_y.element_size()


class ReplayOnlyLTM(StreamModel):
    """
    The LTM trained only from a replay buffer, never directly on the live stream. Each exposure is stored; every
    `period` exposures the model takes `steps` gradient steps, each on `batch` samples drawn uniformly (without
    replacement when the buffer holds enough) from the buffer. Replay ratio = steps x batch / period
    sample-gradients per exposure.

    policy "fifo": a ring buffer of `capacity` slots holding the most recent exposures (age-based forgetting).
    policy "reservoir": reservoir sampling (a uniform sample of everything seen).
    store_uint8: store inputs in [0, 1] as 8-bit (exact for 8-bit images such as MNIST); memory counts the bytes
    actually stored.
    """

    def __init__(self, net, lr, capacity, batch, period, input_shape, steps=1, policy="fifo", store_uint8=True,
                 momentum=0.0, weight_decay=0.0, seed=0, cbp=None):
        if policy not in ("fifo", "reservoir"):
            raise ValueError(f"unknown replay policy {policy}")
        self.net = net
        self.capacity = capacity
        self.batch = batch
        self.period = period
        self.steps = steps
        self.policy = policy
        self.store_uint8 = store_uint8
        self.opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        self.cbp = cbp
        dtype = torch.uint8 if store_uint8 else torch.float32
        self.buf_x = torch.zeros((capacity,) + tuple(input_shape), dtype=dtype)
        self.buf_y = torch.zeros(capacity, dtype=torch.long)
        self.size = 0
        self.seen = 0
        self.head = 0
        self.pending = 0
        self.updates = 0
        self.gen = torch.Generator().manual_seed(seed)

    def _encode(self, x):
        if not self.store_uint8:
            return x
        q = torch.round(x * 255.0)
        return q.clamp(0, 255).to(torch.uint8)

    def _decode(self, x):
        return x.float() / 255.0 if self.store_uint8 else x

    def _store(self, x, y):
        x = self._encode(x)
        for i in range(len(x)):
            if self.policy == "fifo":
                slot = self.head
                self.head = (self.head + 1) % self.capacity
                self.size = min(self.size + 1, self.capacity)
            elif self.size < self.capacity:
                slot = self.size
                self.size += 1
            else:
                slot = int(torch.randint(self.seen + 1, (1,), generator=self.gen))
            if slot < self.capacity:
                self.buf_x[slot] = x[i]
                self.buf_y[slot] = y[i]
            self.seen += 1

    def _replay_step(self):
        if self.size >= self.batch:
            idx = torch.randperm(self.size, generator=self.gen)[:self.batch]
        else:
            idx = torch.randint(self.size, (self.batch,), generator=self.gen)
        self.net.train()
        loss = F.cross_entropy(self.net(self._decode(self.buf_x[idx])), self.buf_y[idx])
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        if self.cbp is not None:
            self.cbp.step()
        self.updates += 1

    def observe(self, x, y):
        with torch.no_grad():
            self.net.eval()
            pred = self.net(x).argmax(1)
        self._store(x, y)
        self.pending += len(x)
        while self.pending >= self.period:
            self.pending -= self.period
            for _ in range(self.steps):
                self._replay_step()
        return pred

    @torch.no_grad()
    def predict(self, x):
        self.net.eval()
        return self.net(x)

    def memory_values(self):
        return param_values(self.net) + self.buf_x.numel() + self.buf_y.numel()

    def memory_bytes(self):
        return param_bytes(self.net) + self.buf_x.numel() * self.buf_x.element_size() \
            + self.buf_y.numel() * self.buf_y.element_size()


def sample_action(logits, gen):
    """The label drawn from softmax(logits) [1, C], with the generator `gen` (the sparse-reward task's actions)."""
    return torch.multinomial(F.softmax(logits, dim=1), 1, generator=gen)[:, 0]


class EligibilityTrace:
    """
    Backward credit for the sparse-reward task (Dave 3 Dec 2026: an inductive bias for temporal correlation; samples
    just before a rewarded one are assumed to share its label). Keeps the last `window` samples (image, rewarded or
    already credited). On a reward, the sample k steps back (k = 1..window) is credited with the rewarded label with
    probability weights[k - 1] (its expected weight), unless it was itself rewarded or already credited. The model
    decides where the credited samples go (the STM, the LTM's buffer or both). No boundary or cluster information is
    used: only the order of the samples and the rewards.
    """

    def __init__(self, window, weights, seed):
        if window < 1 or len(weights) != window:
            raise ValueError("one weight per lag 1..window")
        self.window = window
        self.weights = list(weights)
        self.recent = collections.deque(maxlen=window)  # [image, used] (used: rewarded or credited)
        self.gen = torch.Generator().manual_seed(seed)
        self.credited = 0

    def step(self, x, rewarded, label):
        """Record the current sample; if it was rewarded, return [(image, label)] for the credited earlier samples."""
        out = []
        if rewarded:
            for k, item in enumerate(reversed(self.recent), start=1):
                if item[1]:
                    continue
                if torch.rand(1, generator=self.gen).item() < self.weights[k - 1]:
                    item[1] = True
                    out.append((item[0], label))
        self.recent.append([x, bool(rewarded)])
        self.credited += len(out)
        return out


class BufferedReplayLTM(StreamModel):
    """
    The replay-only LTM with a pluggable buffer (single_stream/buffers.py). Each exposure is offered to the buffer
    as the parts (x, y) with a novelty score: the LTM's error on it, 1 - p(y | x), from the same pre-update forward
    pass that gives the online prediction. Novelty is defined here, not in the buffer: it is a function of the LTM. Every `period` exposures the LTM takes `steps` gradient steps, each on `batch` samples drawn
    from the buffer; it is never trained on the live sample. With RingBuffer and no gate this is ReplayOnlyLTM.
    """

    def __init__(self, net, lr, buffer, batch, period, steps=1, momentum=0.0, weight_decay=0.0, cbp=None,
                 optimizer="sgd", live=False):
        self.net = net
        self.buffer = buffer
        self.batch = batch
        self.period = period
        self.steps = steps
        self.live = live  # also train on the live sample: each update's batch = it + `batch` buffer draws
        self.opt = make_optimizer(optimizer, net.parameters(), lr, momentum, weight_decay)
        self.cbp = cbp
        self.pending = 0
        self.updates = 0

    @staticmethod
    def novelty(logits, y):
        return 1.0 - F.softmax(logits, dim=1).gather(1, y[:, None]).squeeze(1)

    store_prev = False  # paired STM (Dave 4 Dec 2026): the buffer also stores each sample's predecessor (part 3)
    prev = None         # set by the owner before observe: the current sample's predecessor

    def _parts(self, x, y, prev=None):
        if not self.store_prev:
            return (x, y)
        return (x, y, prev if prev is not None else (self.prev if self.prev is not None else x))

    def _replay_step(self, live=None):
        parts, idx = self.buffer.sample(self.batch)
        bx, by = parts[0], parts[1]
        self.net.train()
        if live is not None:
            bx, by = torch.cat([live[0], bx]), torch.cat([live[1], by])
        logits = self.net(bx)
        n_live = 0 if live is None else len(live[1])
        self.buffer.rescore(idx, self.novelty(logits[n_live:].detach(), by[n_live:]))  # pre-update error, free
        loss = F.cross_entropy(logits, by)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        if self.cbp is not None:
            self.cbp.step()
        self.updates += 1

    def observe(self, x, y):
        with torch.no_grad():
            self.net.eval()
            logits = self.net(x)
        self.buffer.write(self._parts(x, y), self.novelty(logits, y))
        self.advance(len(x), (x, y) if self.live else None)
        return logits.argmax(1)

    def advance(self, n, live=None):
        """Count n exposures; every `period`, a replay update (a sleep) of `steps` steps."""
        self.pending += n
        while self.pending >= self.period:
            self.pending -= self.period
            if self.buffer.written == 0:
                continue  # the gate has stored nothing yet
            for _ in range(self.steps):
                self._replay_step(live)

    def observe_reward(self, x, reward_fn, gen, force_action=None):
        """Sparse-reward task (Dave 1 Dec 2026), one sample: the action is drawn from the softmax of the LTM's output
        (`gen`); reward_fn(action) -> 1 or 0. The LTM learns only from rewarded outcomes: a rewarded sample is stored
        with its action as the label; an unrewarded one is not stored. Sleeps keep their period in exposures.
        Returns (action [1], reward).
        ER (--replay-live; Dave 10 Dec 2026): a rewarded live sample also joins each of its updates' batches with the
        action as its label, as the live sample does in observe; an unrewarded one does not (no label is known)."""
        if self.live and self.elig is not None:
            raise ValueError("--replay-live with the eligibility trace is not supported")
        with torch.no_grad():
            self.net.eval()
            logits = self.net(x)
        # force_action: the --reward-trace control (Dave 17 Dec 2026): another run's answer, not sampled
        a = sample_action(logits, gen) if force_action is None else torch.tensor([force_action])
        r = reward_fn(int(a[0]))
        if r > 0:  # a penalty (-1, Dave 17 Dec 2026) gives no label, so it is not learnt (like-for-like rule)
            self.buffer.write((x, a), self.novelty(logits, a))
        if self.elig is not None:
            for xn, yn in self.elig.step(x, int(r > 0), a):
                self.buffer.write((xn, yn), self.novelty(self.predict(xn), yn))
        self.advance(len(x), (x, a) if (self.live and r > 0) else None)
        return a, r

    elig = None  # an EligibilityTrace: credited samples go into the buffer (the LTM alone's pseudo-labels)

    @torch.no_grad()
    def predict(self, x):
        self.net.eval()
        return self.net(x)

    def memory_values(self):
        return param_values(self.net) + self.buffer.num_values()


class CLSModel(StreamModel):
    """
    LTM + replay + RL STM. The LTM is a BufferedReplayLTM (trained only from its replay buffer) whose net takes a
    bias (BiasableTransformer); the STM (single_stream/stm.py) biases it. Per exposure, in order:

    1. STM learning episodes on the live sample ("thinking time"; the online prediction is the first episode's
       output, before it learns). Fixed: `repeats` episodes. Adaptive (`block` > 0, as in stm_frozen, Dave 3 Nov
       2026): blocks of `block` episodes, after each block the STM's answer is probed (policy mean, no learning);
       stop when its p(y) reaches `stop_p`, or when it is right (p(y) >= .5) and `patience` blocks in a row gained
       less than `gain_eps`; `repeats` is then the cap.
    2. STM replay episodes on samples drawn from the LTM's buffer (its own priority), learning: `interleave` before
       each repeat after the first (as stm_frozen's interleave), plus `replay_ratio` per exposure on average.
    3. The LTM's own step (buffer write; every `period` exposures, a replay update of `steps` steps).
    4. `reset_on_sleep` (Dave 5 Nov 2026): after each LTM replay update (a sleep), the STM restarts from its initial
       state (a fresh RLSTM from `stm_factory`), so it never double-counts what the LTM has just consolidated.
       `reset_every` (Dave 29 Nov 2026): reset only after every n-th sleep (1 = each sleep), so the STM spans n sleeps;
       0 = never (the STM is kept for the whole run).

    `stm_buffer` (Dave 8 Nov 2026): the STM's own replay buffer (a RingBuffer = FIFO, or a PriorityBuffer), or None
    to replay from the LTM's buffer. Each live sample is written to it while the STM is online, with novelty = the
    STM's error on it, 1 - p(y), before learning; replayed samples are rescored with the replay episode's error. It is
    never wiped (not at sleeps either): older samples age out as new ones arrive.

    `recency_halflife` (Dave 29 Nov 2026, "shared-recent"): with the LTM's buffer (stm_buffer None), the STM's replay
    draws weight each stored sample by 2^(-age / halflife) (age in exposures since it was written; the buffer is
    written every exposure) instead of the LTM's priority: recent samples mostly, with a tail into older classes.

    `trace` (diagnostic, Dave 8 Nov 2026): None, or a list to which each live exposure appends a record of the
    adaptive loop: p(y) before learning (p0), per block the probe after the live episode and after the next
    interleaved replay episode, the repeats used, why it stopped, and p(y) at the end (p_end). The extra probes run
    under a forked RNG, so tracing does not change the training trajectory.

    `stm_delay` (Dave 5 Nov 2026): the STM comes online only after this many exposures since the model started (a
    biasing STM cannot help an untrained LTM; a one-off, not a reaction to the LTM's performance). Before then the
    STM neither learns nor biases: the model is its LTM (predictions unbiased), and the LTM's sleeps run as usual.

    Evaluation (`predict`): one STM episode per image, no learning, the policy mean as bias (eval_bias), output =
    the LTM logits after the last bias. `predict_variants` also returns the unbiased LTM logits from the same pass
    (step 0), so the STM's contribution is measured on identical LTM weights.

    `side`: a SideRNG for the STM's random numbers (None: shared with the LTM).
    """

    def __init__(self, ltm, stm, repeats=1, replay_ratio=0.0, learn_live=True, block=0, stop_p=1.0, patience=0,
                 gain_eps=0.02, interleave=0, reset_on_sleep=False, reset_every=1, stm_factory=None, stm_delay=0, stm_buffer=None,
                 recency_halflife=None, side=None):
        if reset_on_sleep and stm_factory is None:
            raise ValueError("reset_on_sleep needs stm_factory")
        if recency_halflife is not None and (stm_buffer is not None or recency_halflife <= 0):
            raise ValueError("recency_halflife: > 0, and only with the LTM's buffer (stm_buffer None)")
        self.recency_halflife = recency_halflife
        if reset_every < 0:
            raise ValueError("reset_every must be >= 0 (0 = never)")
        self.ltm = ltm
        self.stm = stm
        self.repeats = repeats
        self.replay_ratio = replay_ratio
        self.learn_live = learn_live
        self.block = block
        self.stop_p = stop_p
        self.patience = patience
        self.gain_eps = gain_eps
        self.interleave = interleave
        self.reset_on_sleep = reset_on_sleep
        self.reset_every = reset_every
        self.sleeps = 0
        self.stm_factory = stm_factory
        self.stm_delay = stm_delay
        self.stm_buffer = stm_buffer
        self.side = side
        self.exposures = 0
        self.replay_pending = 0.0
        self.replay_episodes = 0
        self.live_episodes = 0
        self.resets = 0
        self.stm_episodes_before = 0  # learning episodes of STMs discarded by resets
        self.trace = None
        self.util_history = []  # record_utilisation, one per STM lifetime
        self.last_reset = 0  # exposure count at the last STM reset (diagnostics)

    @property
    def buffer(self):
        return self.ltm.buffer

    @property
    def updates(self):
        return self.ltm.updates

    def _replay(self, n):
        if self.unrewarded is not None:
            for _ in range(n):
                self._replay_reward_task()
            return
        buffer = self.ltm.buffer if self.stm_buffer is None else self.stm_buffer
        for _ in range(n):
            if buffer.written == 0:
                return
            gen = self.side.gen if self.side is not None and self.stm_buffer is None else None
            if self.recency_halflife is not None and self.stm_buffer is None:
                parts, idx = buffer.sample_recent(1, self.recency_halflife, generator=gen)
            else:
                parts, idx = buffer.sample(1, generator=gen)
            bx, by, bp = self._split(parts)
            res = self.stm.episode(bx, by, learn=True, prev=bp)
            if self.stm_buffer is not None:
                buffer.rescore(idx, self.ltm.novelty(res["logits"][-1].detach(), by))
            self.replay_episodes += 1

    @torch.no_grad()
    def _probe(self, x, y, prev=None, window=None):
        logits = self.stm.episode(x, prev=prev, window=window)["logits"][-1]
        return float(F.softmax(logits, dim=1).gather(1, y[:, None]).mean())

    def _quiet_probe(self, x, y, prev=None, window=None):
        with torch.random.fork_rng(devices=[]):
            return self._probe(x, y, prev, window)

    learn_penalty = False  # the 3-way sparse-reward task: think away from an answer that earned -1
    penalty_stop = None  # the -1 loop's target p(a) <= penalty_stop; None: 1 - stop_p, as the +1 loop (Dave 18 Dec 2026)

    @torch.no_grad()
    def _quiet_dist(self, x, prev=None):
        """The biased output's full softmax on x (as _quiet_probe: under a forked RNG, so it changes nothing)."""
        with torch.random.fork_rng(devices=[]):
            return F.softmax(self.stm.episode(x, prev=prev)["logits"][-1], dim=1)[0].tolist()

    def _avoid(self, x, a, prev=None):
        """Thinking away from a wrong answer (Dave 17 Dec 2026, a -1 in the 3-way sparse-reward task): as _live, but each
        episode is scored on q = 1 - p(a) (RLSTM.episode(avoid=a)) and the probe stops once p(a) <= penalty_stop
        (default 1 - stop_p), or after `patience` blocks without gain, or at the cap; interleaved replay as _live.
        With `trace` set, appends a record (kind "avoid"): the full softmax before and after, p(a) per block, the
        repeats used and why it stopped."""
        target = 1.0 - (self.penalty_stop if self.penalty_stop is not None else 1.0 - self.stop_p)
        q = lambda: 1.0 - self._probe(x, a, prev)
        q_prev = q() if self.block > 0 else None
        flat = 0
        rec = None
        if self.trace is not None:
            rec = {"kind": "avoid", "dist0": self._quiet_dist(x, prev), "blocks": [], "stop": "cap"}
        for k in range(self.repeats):
            if k > 0:
                self._replay(self.interleave)
            self.stm.episode(x, learn=True, avoid=a, prev=prev)
            self.live_episodes += 1
            if self.block > 0 and (k + 1) % self.block == 0 and k + 1 < self.repeats:
                q_now = q()
                if rec is not None:
                    rec["blocks"].append([k + 1, 1.0 - q_now])
                flat = flat + 1 if q_now - q_prev < self.gain_eps else 0
                if q_now >= target or (self.patience and q_now >= 0.5 and flat >= self.patience):
                    if rec is not None:
                        rec["stop"] = "target" if q_now >= target else "patience"
                    break
                q_prev = q_now
        if rec is not None:
            rec.update(repeats=k + 1, dist_end=self._quiet_dist(x, prev))
            self.trace.append(rec)

    def _live(self, x, y, prev=None, window=None):
        pred = None
        first = None
        p_prev = self._probe(x, y, prev, window) if self.block > 0 else None
        flat = 0
        rec = None
        if self.trace is not None:
            rec = {"p0": p_prev if p_prev is not None else self._quiet_probe(x, y, prev, window), "blocks": [], "stop": "cap"}
        for k in range(self.repeats):
            if k > 0:
                self._replay(self.interleave)
                if rec is not None and rec["blocks"] and len(rec["blocks"][-1]) == 2:
                    rec["blocks"][-1].append(self._quiet_probe(x, y, prev, window))  # after the replay that follows the probe
            res = self.stm.episode(x, y, learn=self.learn_live, prev=prev, window=window)
            self.live_episodes += 1
            if pred is None:
                first = res["logits"][-1].detach()
                pred = first.argmax(1)
            if self.block > 0 and (k + 1) % self.block == 0 and k + 1 < self.repeats:
                p_now = self._probe(x, y, prev, window)
                if rec is not None:
                    rec["blocks"].append([k + 1, p_now])
                flat = flat + 1 if p_now - p_prev < self.gain_eps else 0
                if p_now >= self.stop_p or (self.patience and p_now >= 0.5 and flat >= self.patience):
                    if rec is not None:
                        rec["stop"] = "stop_p" if p_now >= self.stop_p else "patience"
                    break
                p_prev = p_now
        if self.stm_buffer is not None:
            self.stm_buffer.write((x, y), self.ltm.novelty(first, y))
        if rec is not None:
            rec.update(repeats=k + 1, p_end=self._quiet_probe(x, y, prev, window))
            self.trace.append(rec)
        return pred

    @property
    def online(self):
        """Whether the STM is online (learning and biasing)."""
        return self.exposures >= self.stm_delay

    def observe(self, x, y):
        prev = self._context(x)
        self.ltm.prev = prev
        if not self.online:
            self.exposures += len(x)
            self.prev_x = x
            return self.ltm.observe(x, y)
        self.exposures += len(x)
        self._ensure_key_fit()
        with side_context(self.side):
            pred = self._live(x, y, prev if self.paired else None)
            self.replay_pending += self.replay_ratio
            while self.replay_pending >= 1:
                self.replay_pending -= 1
                self._replay(1)
        before = self.ltm.updates
        self.ltm.observe(x, y)
        self.prev_x = x
        self._after_ltm(before)
        return pred

    def fit_key_conditioning(self):
        """With "whiten" conditioning (Dave 4 Dec 2026): fit the STM's conditioners on the first observations of the
        samples in the LTM's buffer (its current contents; no labels used). Called when the STM comes online and
        after each reset, so the address tracks the LTM's features. A no-op for the other methods."""
        m = self.stm.model
        if m.config.input_conditioning != "whiten":
            return
        buf = self.ltm.buffer
        x, _, prev = self._split(buf.unpack(buf.buf[:buf.size]))
        if m.token_conditioner is not None:  # token address: fitted on the buffer's tokens (frozen features)
            m.token_conditioner.fit(self.stm.token_key(x))
            self.key_fits += 1
            return
        with torch.no_grad():
            out = self.stm._ltm(x, None)
            out_prev = self.stm._ltm(prev if prev is not None else x, None) if self.paired else None
            obs = self.stm.observation(out, torch.zeros(len(x), m.bias_size), out_prev)
        m.input_conditioner_first.fit(obs)
        m.input_conditioner_all.fit(obs)
        self.key_fits += 1

    key_fits = 0

    def _ensure_key_fit(self):
        if self.key_fits == 0:
            self.fit_key_conditioning()

    prev_x = None  # the previous stream image (the paired STM's context)
    enc_window = None  # cue-delay task: the final encodings of the last K stream steps (most recent first)

    def enable_window(self, k):
        """Cue-delay task (Dave 7 Dec 2026): keep each step's final, steered encoding for the next k steps."""
        if self.stm.model.config.context_images != k:
            raise ValueError("the STM must be built with context_images = k")
        self.enc_window = collections.deque(maxlen=k)

    def window_vector(self):
        """The window as one vector (most recent first; empty slots zero), or None with a window of 0 (no history)."""
        return self.stm.window_of(self.enc_window, self.enc_window.maxlen, self.stm.encoding_size())

    def observe_cue(self, x, reward_fn, gen):
        """One step of the cue-delay task (the LTM is frozen: no buffer writes, no sleeps, no resets). The answer is
        drawn (`gen`) from the softmax of the steered LTM output of one STM episode (policy mean) that also observes
        the window of earlier steps' final encodings; reward_fn(answer) -> 1 or 0. Rewarded: the STM thinks on the
        step (current image + its window) with the answer as the label (the adaptive loop of _live). This episode's
        final encoding then enters the window. Returns (answer [1], reward)."""
        if self.enc_window is None:
            raise ValueError("call enable_window first")
        self.exposures += len(x)
        self._ensure_key_fit()
        w = self.window_vector()
        with side_context(self.side):
            with torch.no_grad():
                res = self.stm.episode(x, window=w)
            a = sample_action(res["logits"][-1], gen)
            r = reward_fn(int(a[0]))
            if r:
                self._live(x, a, window=w)
        self.enc_window.appendleft(res["final_encoding"])
        return a, r

    @staticmethod
    def lambda_return(rewards, values, gamma, lam):
        """The truncated λ-return of the oldest of N kept steps (cue-delay, option 1, Dave 7 Dec 2026): rewards r_0..r_{N-1},
        values V_1..V_N (the critic's value at the first state of each later step, V_N the bootstrap). Backwards:
        G_{N-1} = r_{N-1} + gamma V_N; G_k = r_k + gamma ((1 - lam) V_{k+1} + lam G_{k+1}). N = 1 is one-step TD."""
        g = rewards[-1] + gamma * values[-1]
        for k in range(len(rewards) - 2, -1, -1):
            g = rewards[k] + gamma * ((1 - lam) * values[k] + lam * g)
        return g

    def enable_td(self, gamma, label_learning=True, lam=0.0, horizon=1):
        """Cue-delay v2 (Dave 7 Dec 2026; plan.md "Cue-delay task", v2): chain the STM's episodes across stream steps.
        Every step's answer episode samples its bias (on-policy) and is collected; when the next step's episode has run,
        the collected one is updated with return r + gamma * V(next episode's first state) at every thinking step
        (r: the stream reward of its answer; no label needed). label_learning keeps v1's thinking with the answer as the
        label on rewarded steps.
        Option 1 (Dave 7 Dec 2026): with horizon N > 1 the last N episodes are kept and the oldest is updated, N steps
        late, toward the truncated λ-return over them (lambda_return), so the real reward reaches the episodes up to N
        steps back directly, weighted by (gamma lam)^k. horizon 1 (any lam) is the one-step update above."""
        if horizon < 1:
            raise ValueError("horizon >= 1")
        self.td_gamma, self.td_label, self.td_lam, self.td_horizon = gamma, label_learning, lam, horizon
        self.td_pending, self.td_stats = collections.deque(), []

    def observe_cue_td(self, x, reward_fn, gen):
        """One cue-delay step under v2 (see enable_td): the sampled episode (with the window) answers, its reward is
        observed, the previous step's episode is updated with the bootstrapped return, and this one is held for the
        next step. Returns (answer [1], reward)."""
        if self.enc_window is None or not hasattr(self, "td_gamma"):
            raise ValueError("call enable_window and enable_td first")
        self.exposures += len(x)
        self._ensure_key_fit()
        w = self.window_vector()
        with side_context(self.side):
            with torch.no_grad():
                res = self.stm.episode(x, window=w, sample=True, collect=True)
            a = sample_action(res["logits"][-1], gen)
            r = reward_fn(int(a[0]))
            self.td_pending.append((res["deferred"], float(r), float(res["values"][0, 0])))
            if len(self.td_pending) > self.td_horizon:   # the oldest is due: its λ-return over the kept steps
                kept = list(self.td_pending)
                g = self.lambda_return([e[1] for e in kept[:-1]], [e[2] for e in kept[1:]], self.td_gamma, self.td_lam)
                deferred = self.td_pending.popleft()[0]
                self.td_stats.append(self.stm.td_update(deferred, torch.full((len(deferred[0]), 1), g)))
            if r and self.td_label:
                self._live(x, a, window=w)
        self.enc_window.appendleft(res["final_encoding"])
        return a, r

    def enable_episodic(self, length=8, rollouts=16, groups=2, burn_in=2, unrewarded_rate=0.125, capacity=200,
                        seed=0, stop_p=None, max_groups=1, max_groups_surprise=None, answer_epsilon=0.0):
        """Episodic mode (cue-delay v3, Dave 8 Dec 2026; plan.md "Cue-delay task", v3): the STM learns from rollouts
        of short stored image sequences ending in a reward, not from repeated thinking on one image.
          live:    each step one ordinary episode (policy mean) with the window, as v1; the answer is sampled from its
                   output; no learning on the live path.
          storing: the last `length` images; on a reward they are stored with the answer (= the label revealed); on an
                   unrewarded step, with probability unrewarded_rate, with the unrewarded answer. Episodic buffer of
                   `capacity` sequences (oldest dropped).
          learning, after each stored sequence: `groups` sequences (the new one, then random stored ones), each
                   replayed `rollouts` times (RLSTM.rollout: the window regenerated, the first burn_in images unlearnt,
                   biases sampled). The final step's output is scored: rewarded sequence -> the graded score against
                   the label (step_score) for every rollout; unrewarded -> 0 for rollouts whose sampled answer is the
                   unrewarded one, the others unknown (dropped). The return (that score at the last thinking step,
                   discounted by stm_discount per step back) trains the whole rollout; group-normalised advantage
                   (RLSTM.rollout_update).
        v3b (Dave 8 Dec 2026): a new rewarded sequence is replayed in groups until the mean p(label) of its rollouts'
        final outputs reaches stop_p, at most max_groups groups (v1's adaptive repeats, on sequences); the default
        (max_groups 1) is v3's single group.
        v3c (Dave 8 Dec 2026, option a): reward-only learning kept; a constant exploration floor on the live answer (with
        probability answer_epsilon a uniformly random class replaces the policy's sampled answer; the policy's own
        answer is kept in last_policy_answer), and a surprising rewarded sequence (its first group's p(label) < .5)
        gets up to max_groups_surprise groups.
        v1 and v2's learning rules are not used. The window size is the one given to enable_window."""
        if self.enc_window is None:
            raise ValueError("call enable_window first")
        if burn_in >= length:
            raise ValueError("burn_in < length")
        if max_groups < 1:
            raise ValueError("max_groups >= 1")
        self.ep = dict(length=length, rollouts=rollouts, groups=groups, burn_in=burn_in, rate=unrewarded_rate,
                       stop_p=stop_p, max_groups=max_groups, max_groups_surprise=max_groups_surprise or max_groups,
                       epsilon=answer_epsilon)
        self.last_policy_answer = None
        self.ep_recent = collections.deque(maxlen=length)
        self.ep_buffer = collections.deque(maxlen=capacity)
        self.ep_rng = np.random.default_rng(seed)
        self.ep_stats = []

    def observe_cue_episodic(self, x, reward_fn, gen):
        """One cue-delay step in episodic mode (see enable_episodic). Returns (answer [1], reward)."""
        if not hasattr(self, "ep"):
            raise ValueError("call enable_episodic first")
        self.exposures += len(x)
        self._ensure_key_fit()
        w = self.window_vector()
        with side_context(self.side):
            with torch.no_grad():
                res = self.stm.episode(x, window=w)
            a = sample_action(res["logits"][-1], gen)
            self.last_policy_answer = int(a[0])
            if self.ep["epsilon"] > 0 and float(torch.rand(1, generator=gen)) < self.ep["epsilon"]:
                a = torch.randint(0, res["logits"].shape[-1], (1,), generator=gen)
            r = reward_fn(int(a[0]))
            self.enc_window.appendleft(res["final_encoding"])
            self.ep_recent.append(x)
            if len(self.ep_recent) == self.ep["length"] and (r or self.ep_rng.random() < self.ep["rate"]):
                self.ep_buffer.append((list(self.ep_recent), int(a[0]), bool(r)))
                new = self.ep_buffer[-1]
                cap, g = (self.ep["max_groups"] if new[2] else 1), 0
                while g < cap:                                            # adaptive repeats (v3b) on a rewarded one
                    p = self._learn_sequence(*new)
                    if g == 0 and p is not None and p < 0.5:
                        cap = max(cap, self.ep["max_groups_surprise"])   # surprising (v3c)
                    g += 1
                    if self.ep["stop_p"] is not None and p is not None and p >= self.ep["stop_p"]:
                        break
                for i in self.ep_rng.integers(0, len(self.ep_buffer), self.ep["groups"] - 1):
                    self._learn_sequence(*self.ep_buffer[i])
        return a, r

    @torch.no_grad()
    def observe_cue_eval(self, x, gen, write="steered"):
        """Cue-delay ablation (Dave 8 Dec 2026): one step with no learning and no storing; the policy's own answer
        (no exploration floor). write: "steered" puts this step's final steered encoding in the window, as in
        training; "unbiased" puts the LTM's unbiased encoding of x there instead (an intervention by the harness, which
        cuts what the STM's steering wrote). Returns the answer [1]."""
        w = self.window_vector()
        with side_context(self.side):
            res = self.stm.episode(x, window=w)
            a = sample_action(res["logits"][-1], gen)
            if write == "steered":
                enc = res["final_encoding"]
            elif write == "unbiased":
                out = self.stm._ltm(x, None)
                enc = torch.cat([out["features"], out["logits"]], dim=1)
            else:
                raise ValueError(write)
        self.enc_window.appendleft(enc)
        return a

    def _learn_sequence(self, xs, answer, rewarded):
        """One group of rollouts of a stored sequence and its update (see enable_episodic). Returns the rollouts' mean
        p(label) of the final output for a rewarded sequence (before the update), else None."""
        G = self.ep["rollouts"]
        steps, logits = self.stm.rollout(xs, self.enc_window.maxlen, G, self.ep["burn_in"])
        m = self.stm.model
        p_label = None
        if rewarded:
            final = m.step_score(logits, torch.full((G,), answer))
            p_label = float(torch.softmax(logits, 1)[:, answer].mean())
            keep = None
        else:
            keep = torch.multinomial(torch.softmax(logits, 1), 1)[:, 0] == answer
            final = torch.zeros(G)
        S = sum(len(st[0]) for st in steps)
        disc = m.config.discount_factor ** torch.arange(S - 1, -1, -1, dtype=torch.float32)
        returns = disc[:, None] * final[None, :]
        if keep is not None and not keep.any():
            return None
        self.ep_stats.append({"rewarded": rewarded, "kept": int(G if keep is None else keep.sum()), "p_label": p_label,
                              "score_mean": float(final.mean()), **self.stm.rollout_update(steps, returns, keep)})
        return p_label

    @property
    def paired(self):
        return bool(self.stm.model.config.context_images)

    def _context(self, x):
        """The current sample's context image: the previous stream image (the first sample's own image)."""
        return self.prev_x if self.prev_x is not None else x

    @staticmethod
    def _split(parts):
        """Buffer parts -> (image, label, context or None)."""
        return parts[0], parts[1], (parts[2] if len(parts) > 2 else None)

    def record_utilisation(self):
        """Diagnostics (Dave 3 Dec 2026, clique diversity): the current STM's cell usage over its lifetime (actor and
        critic encoders: fraction of cells ever in a clique, normalised usage entropy), appended to util_history."""
        m = self.stm.model
        if m.config.encoder_sparsity > 0 and self.stm.episodes > 0:
            rec = {}
            for name, net in (("actor", m.model_actor), ("critic", m.model_critic)):
                rec.update({f"{name}_{k}": v for k, v in net.utilisation().items()})
            self.util_history.append(rec)

    def _after_ltm(self, before):
        """Count a sleep if the LTM has just had a replay update; reset the STM after every reset_every-th."""
        if self.ltm.updates > before:
            self.sleeps += 1
        if self.reset_on_sleep and self.ltm.updates > before and self.reset_every and self.sleeps % self.reset_every == 0:
            self.record_utilisation()
            self.stm_episodes_before += self.stm.episodes
            with side_context(self.side):
                self.stm = self.stm_factory()
            if self.key_fits:
                self.fit_key_conditioning()
            self.resets += 1
            self.last_reset = self.exposures

    @torch.no_grad()
    def predict(self, x, prev=None):
        """prev: context images for the paired STM (Dave 4 Dec 2026: evaluation pairs each image with a partner)."""
        if not self.online:
            return self.ltm.predict(x)
        self._ensure_key_fit()  # the first checkpoint after the pre-training comes before the first online exposure
        return self.stm.episode(x, prev=prev)["logits"][-1]

    @torch.no_grad()
    def predict_variants(self, x, prev=None):
        if not self.online:
            logits = self.ltm.predict(x)
            return {"stm": logits, "ltm": logits}
        self._ensure_key_fit()
        logits = self.stm.episode(x, prev=prev)["logits"]
        return {"stm": logits[-1], "ltm": logits[0]}

    def memory_values(self):
        extra = self.stm_buffer.num_values() if self.stm_buffer is not None else 0
        if self.unrewarded is not None:
            extra += self.unrewarded.num_values()
        return self.ltm.memory_values() + self.stm.num_values() + extra

    # Sparse-reward task (Dave 1 Dec 2026; single_stream_paper plan.md, "RL task") -----------------------------------

    def enable_reward_task(self, unrewarded, store_p, seed):
        """unrewarded: a RingBuffer of (image, action) for samples that earned no reward, written with probability
        store_p; the LTM's buffer holds only rewarded samples (label = the rewarded action). The STM replays from
        both: the source drawn in proportion to their sizes (uniform over the union when the LTM's buffer is drawn
        uniformly), an unrewarded sample learnt with zero_for (stm.episode). seed: the store and answer draws."""
        if self.stm_buffer is not None:
            raise ValueError("the sparse-reward task replays from the LTM's buffer (no own STM buffer)")
        self.unrewarded = unrewarded
        self.store_p = store_p
        self.task_gen = torch.Generator().manual_seed(seed)

    unrewarded = None
    learn_zeros = True  # ablation (Dave 5 Dec 2026): False = the STM ignores unrewarded samples (no update, no store)
    elig = None
    trace_to = None  # "stm": the STM thinks on credited samples; "ltm": they go into the LTM's buffer; "both"

    def enable_trace(self, trace, to):
        if to not in ("stm", "ltm", "both"):
            raise ValueError("trace_to: stm, ltm or both")
        self.elig, self.trace_to = trace, to

    def _replay_reward_task(self):
        n_l, n_u = self.ltm.buffer.size, self.unrewarded.size
        if n_l + n_u == 0:
            return
        gen = self.side.gen if self.side is not None else None
        if torch.rand(1, generator=gen).item() * (n_l + n_u) < n_u:
            parts, _ = self.unrewarded.sample(1, generator=gen)
            bx, ba, bp = self._split(parts)
            self.stm.episode(bx, learn=True, zero_for=ba, generator=self.task_gen, prev=bp)
        else:
            if self.recency_halflife is not None:
                parts, _ = self.ltm.buffer.sample_recent(1, self.recency_halflife, generator=gen)
            else:
                parts, _ = self.ltm.buffer.sample(1, generator=gen)
            bx, by, bp = self._split(parts)
            self.stm.episode(bx, by, learn=True, prev=bp)
        self.replay_episodes += 1

    def observe_reward(self, x, reward_fn, gen):
        """One sample of the sparse-reward task. The action is drawn (`gen`) from the softmax of the biased LTM output
        (one STM episode, policy mean, no learning); reward_fn(action) -> 1 or 0. Rewarded: the STM thinks on the
        sample with the action as its label (the adaptive loop of _live, with interleaved replay), and the LTM stores
        it. Unrewarded: one STM episode learnt with zero_for, the sample kept for STM replay with probability store_p,
        and the LTM stores nothing. A penalty (-1, Dave 17 Dec 2026; learn_penalty): the STM thinks away from its answer
        (_avoid), and the LTM stores nothing. The LTM's sleeps and the STM resets as observe. Returns (action [1], reward)."""
        if self.unrewarded is None:
            raise ValueError("call enable_reward_task first")
        if not self.online:
            raise ValueError("the sparse-reward task starts when the STM is online (after the dense pre-training)")
        self.exposures += len(x)
        self._ensure_key_fit()
        prev = self._context(x) if self.paired else None
        if self.paired and self.elig is not None:
            raise ValueError("the paired STM and the eligibility trace are not combined")
        with side_context(self.side):
            with torch.no_grad():
                logits = self.stm.episode(x, prev=prev)["logits"][-1]
            a = sample_action(logits, gen)
            r = reward_fn(int(a[0]))
            credited = self.elig.step(x, int(r > 0), a) if self.elig is not None else []
            if r > 0:
                self._live(x, a, prev)
                if self.trace_to in ("stm", "both"):
                    for xn, yn in credited:
                        self._live(xn, yn)  # thinks on a credited sample as on a rewarded one
            elif r < 0 and self.learn_penalty:  # -1 (Dave 17 Dec 2026): think away from the wrong answer
                self._avoid(x, a, prev)
            elif r == 0 and self.learn_zeros:
                self.stm.episode(x, learn=True, zero_for=a, generator=self.task_gen, prev=prev)
                self.live_episodes += 1
                if torch.rand(1, generator=self.task_gen).item() < self.store_p:
                    self.unrewarded.write((x, a) if prev is None else (x, a, prev), torch.zeros(1))
            self.replay_pending += self.replay_ratio
            while self.replay_pending >= 1:
                self.replay_pending -= 1
                self._replay(1)
        before = self.ltm.updates
        if r > 0:
            self.ltm.buffer.write(self.ltm._parts(x, a, prev), self.ltm.novelty(self.ltm.predict(x), a))
        if self.trace_to in ("ltm", "both"):
            for xn, yn in credited:
                self.ltm.buffer.write((xn, yn), self.ltm.novelty(self.ltm.predict(xn), yn))
        self.ltm.advance(len(x))
        self.prev_x = x
        self._after_ltm(before)
        return a, r
