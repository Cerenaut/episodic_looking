"""
RL STM episode loop (lean loop, Dave 1 Nov 2026: replaces the gym agent/env of environment/cifar for the image
harness; the model code is environment/mnist/mnist_model.py).

An episode is one image (or a batch of images, evaluated independently in parallel) and T steps:

  step 0:   the LTM classifies the image with no bias; observation o_0 = [features, bias 0, logits] enters the
            history (and is the episode's first observation, the default mask key).
  step t:   the critic values the history, V_t; the actor reads the history and the values of the history steps
            and emits a bias a_t; the LTM classifies the image again under a_t; o_{t+1} enters the history.
  output:   the LTM logits after the last bias (step T).

Training (label given): rewards from the per-step scores (MnistModel.episode_rewards), returns over the episode
(terminal after the last action), one SGD step on the actor and critic losses of the whole episode (minibatch =
one episode), then `actor_updates - 1` further clipped-surrogate actor passes, then recruitment. The LTM is frozen
within the episode and never trained here (it learns from replay, outside). Evaluation: no label, no learning, the
policy mean (or a sample) as the bias. Episodes are independent: nothing is carried from one to the next.

Group-normalised advantage (Dave, 2 Nov 2026): `episode(..., learn=True, defer=True)` returns the episode's update
inputs instead of updating; `group_update` then takes one step on a group of episodes (consecutive repeats of one
image, never mixed with other images' episodes) with advantage (G - group mean) / max(group std, floor) per step,
in place of the critic baseline. The critic still regresses on the returns.
"""
import collections
import math

import torch

from environment.mnist.mnist_model import MnistModel
from util.observation_history import ObservationHistory, ObservationHistoryConfig


def grid_basis(grid, side=7):
    """Fixed basis mapping a grid x grid action to the side x side token bias: each token takes the value of the
    coarse cell it falls in (nearest-cell upsampling). (grid^2, side^2)."""
    cell = (torch.arange(side) * grid) // side
    idx = (cell[:, None] * grid + cell[None, :]).flatten()
    return torch.nn.functional.one_hot(idx, grid * grid).T.float()


def coarse_basis(net, grid):
    """The fixed action basis for a coarse "where" bias (`grid` x `grid` cells upsampled to the token grid) under
    the net's bias mode: where -> grid_basis; what+where -> the identity on the what part, grid_basis on the where
    part (block diagonal). None when grid is 0 (the actor emits the full bias)."""
    if not grid:
        return None
    side = math.isqrt(net.num_tokens)
    if side * side != net.num_tokens or grid > side:
        raise ValueError(f"coarse where grid {grid} needs a square token grid of side >= {grid}")
    where = grid_basis(grid, side)
    if net.bias_mode == "where":
        return where
    if net.bias_mode == "what+where":
        return torch.block_diag(torch.eye(net.d_model), where)
    raise ValueError("a coarse where grid needs the where or what+where bias")


class RLSTM:
    """
    bias_basis: optional fixed (m, bias_size) matrix; the actor then emits m values and the LTM receives
    action @ bias_basis (e.g. a coarse spatial grid for the "where" bias). The STM observes the m-dim action.
    incremental: each action is a change to the bias, which accumulates over the episode (from 0); the LTM receives
    the cumulative bias, and the observation's bias part is the cumulative bias, so the actor can see and cancel
    earlier moves. Otherwise each action is the bias itself.
    grad_stats: record the gradient norm of each parameter group in last_update (diagnostics, ~8% of the time;
    Dave 25 Nov 2026: off in the stream harness, which never reads them).

    With the "first" mask key the key is the episode's first observation, fixed for the whole episode (the
    first-observation conditioner only updates at step 0, recruitment runs after the episode), so the actor's and
    critic's cliques are encoded once at step 0 and reused at the later steps and in the update (exact).

    momentum_active (Dave 25 Nov 2026): SGD momentum only on the episode's active cells. Plain SGD momentum keeps
    moving the cells of earlier samples after their last loss (the buffer decays by `momentum` per update); here a
    cell's weights and momentum buffer are frozen while it is outside the episode's cliques and resume when it is
    selected again. A cell's parameters: its row of each hidden layer (weight and bias), its column of the next
    layer (so the middle layer moves only between two active cells), its column of the output layer. Shared
    parameters (input layer norm, output bias) update every step as before. With every cell active it is plain SGD.
    """

    def __init__(self, ltm_net, model: MnistModel, steps=4, lr=0.01, momentum=0.5, bias_basis=None,
                 incremental=False, grad_stats=True, momentum_active=False, freeze_shared=False):
        self.ltm = ltm_net          # BiasableTransformer (shared with the LTM model; read-only here)
        self.model = model
        self.freeze_shared = freeze_shared
        self.bias_basis = bias_basis
        self.incremental = incremental
        self.grad_stats = grad_stats
        self.momentum_active = momentum_active
        self.momentum = momentum
        self.lr = lr
        self.buffers = {}    # momentum buffers of the momentum_active step
        self.steps = steps
        if freeze_shared:  # diagnostic (Dave 4 Dec 2026): the actor's parameters shared by every clique stay at init
            for p in self._param_groups()["actor_shared"]:
                p.requires_grad_(False)
        self.opt = torch.optim.SGD([p for p in model.get_trainable_parameters() if p.requires_grad], lr=lr,
                                   momentum=momentum)
        self.episodes = 0
        self.recruited = 0
        self.last_update = None   # diagnostics of the last update (losses, advantages, gradient norms)
        self.param_groups = self._param_groups()

    def _param_groups(self):
        """Named parameter groups for diagnostics: actor_shared (input layer norm and output bias, applied to every
        input whatever its clique), actor_hidden (hidden layer weights and biases), actor_out (output weights), critic."""
        groups = {"actor_shared": [], "actor_hidden": [], "actor_out": [], "critic": []}
        out_layer = f"dense-layer-{self.model.config.model_layers - 1}"
        for name, p in self.model.model_actor.named_parameters():
            if "layer-norm" in name or name.endswith(f"{out_layer}.bias"):
                groups["actor_shared"].append(p)
            elif out_layer in name:
                groups["actor_out"].append(p)
            else:
                groups["actor_hidden"].append(p)
        groups["critic"] = list(self.model.model_critic.parameters())
        return groups

    def token_key(self, x):
        """The frozen preprocessor tokens of x [B, num_tokens * token_size], averaged over positions: [B, token_size]."""
        return x.reshape(len(x), self.ltm.num_tokens, self.ltm.token_size).mean(1)

    def observation(self, out, bias, out_prev=None):
        """[features, bias, logits] of the current image; with a context image, then its [features, logits]."""
        parts = [out["features"], bias, out["logits"]]
        if out_prev is not None:
            parts += [out_prev["features"], out_prev["logits"]]
        return torch.cat(parts, dim=1).detach()

    def _input(self, history):
        x = history.get_tensor_vector()
        if self.model.is_first_observation_input():
            x = torch.cat([x, history.get_first()], dim=1)
        return x

    @torch.no_grad()
    def _ltm(self, x, bias):
        self.ltm.eval()
        if bias is not None and self.bias_basis is not None:
            bias = bias @ self.bias_basis
        return self.ltm.run(x, bias)

    def episode(self, x, y=None, learn=False, sample=None, defer=False, zero_for=None, generator=None, prev=None,
                window=None, collect=False, avoid=None):
        """
        x: [B, ...] LTM inputs; y: [B] labels (training) or None. learn requires y or zero_for. sample: draw the bias
        from the policy (default: in training, or when eval_bias is "sample"). Returns a dict of per-step diagnostics:
        logits [T + 1, B, C] (0 = unbiased), values [T, B], bias [T, B, bias_size], and with y: scores [T + 1, B],
        rewards [T, B], returns [T, B].

        zero_for: [B] actions that earned no reward in the stream (sparse-reward task, Dave 1 Dec 2026; B must be 1).
        Only that outcome is known: the episode's answer is drawn from the softmax of its final logits (`generator`);
        if it is the unrewarded action, every step's reward is 0 (the floor of the graded scale) and the STM learns
        from it; otherwise the outcome is unknown and there is no update (result["kept"] False).

        prev: [B, ...] context images (Dave 4 Dec 2026; with model.config.context_images): each step's bias is applied
        to the context image too, and its LTM output (features, logits) joins the observation; only the current
        image's output is the answer, scored and rewarded. A missing context is taken to be the current image.

        window: [B, context_images * (features + logits)] stored encodings of earlier stream steps (Dave 7 Dec 2026,
        cue-delay task): each earlier step's final, steered LTM encoding, frozen when made. Appended unchanged to every
        step's observation in place of re-biased context images (prev). result["final_encoding"] is this episode's
        own [features, logits] after the final bias, for the window of later steps.

        avoid: [B] answers that earned a penalty (the 3-way sparse-reward task, Dave 17 Dec 2026): no label; each step's
        score is the model's avoid_score, 1 - p(avoid) in the reward's form, so learning steers the LTM off them.

        collect (no label, no learning; cue-delay v2, Dave 7 Dec 2026): result["deferred"] holds what td_update needs
        to update on this episode later, once its stream return is known (inputs, value windows, step inputs,
        actions, their log-probabilities, and each step's actor and critic cliques, step-major).
        """
        if learn and y is None and zero_for is None and avoid is None:
            raise ValueError("learning needs the label (or zero_for, an unrewarded action, or avoid, a penalised one)")
        if zero_for is not None and (y is not None or defer or len(x) != 1):
            raise ValueError("zero_for: one sample, no label, no deferred update")
        cfg = self.model.config
        if sample is None:
            sample = learn or cfg.eval_bias == MnistModel.EVAL_BIAS_SAMPLE
        B, H, T = len(x), cfg.history_size, self.steps
        history = ObservationHistory(ObservationHistoryConfig(batch_size=B, history_size=H,
                                                              observation_size=self.model.observation_size))
        bias = torch.zeros(B, self.model.bias_size)
        tok_a = tok_c = None
        if cfg.mask_key_source == "tokens" and cfg.encoder_sparsity > 0:  # the address: the input tokens (stable)
            tok_a, tok_c = self.model.token_cliques(self.token_key(x))
        paired = bool(cfg.context_images) and window is None
        if paired and prev is None:
            prev = x

        def observe(out, bias, ctx_out):
            o = self.observation(out, bias, ctx_out)
            return o if window is None else torch.cat([o, window], dim=1)

        out = self._ltm(x, None)
        obs = observe(out, bias, self._ltm(prev, None) if paired else None)
        if learn:
            self.model.update_input_statistics(obs, history.is_empty())
        history.update(obs)
        value_window = torch.zeros(B, H)

        logits = [out["logits"]]
        inputs, windows, contexts, samples, log_p_old, values = [], [], [], [], [], []
        keys_a, active_a, keys_c, active_c, biases = [], [], [], [], []
        fixed_key = self.model.is_first_observation_input()
        with torch.set_grad_enabled(learn):
            for t in range(T):
                inp = self._input(history)
                ctx = torch.full((B, 1), (T - t) / T) if cfg.step_input else None
                cached = fixed_key and t > 0
                v, kc, ac = self.model.do_critic(inp, ctx, active=tok_c if tok_c is not None else
                                                 (active_c[0] if cached else None))
                value_window = torch.cat([value_window[:, 1:], v.detach()[:, None]], dim=1)
                policy, ka, aa = self.model.do_actor(inp, value_window, ctx, active=tok_a if tok_a is not None else
                                                     (active_a[0] if cached else None))
                a = policy.sample if sample else policy.mean.detach()
                a = a.detach()
                bias = bias + a if self.incremental else a   # bias applied (cumulative if incremental)
                out = self._ltm(x, bias)
                obs = observe(out, bias, self._ltm(prev, bias) if paired else None)
                if learn:
                    self.model.update_input_statistics(obs, history.is_empty())
                history.update(obs)

                logits.append(out["logits"])
                inputs.append(inp)
                windows.append(value_window)
                contexts.append(ctx)
                samples.append(a)
                log_p_old.append(policy.distribution.log_prob(a).sum(-1).detach())
                values.append(v)
                biases.append(bias)
                keys_a.append(ka); active_a.append(aa); keys_c.append(kc); active_c.append(ac)

        result = {"final_encoding": torch.cat([out["features"], out["logits"]], dim=1).detach(),
                  "logits": torch.stack(logits), "values": torch.stack(values).detach(), "bias": torch.stack(biases),
                  "actions": torch.stack(samples), "active_actor": active_a, "active_critic": active_c}
        if zero_for is not None:
            answer = torch.multinomial(torch.softmax(logits[-1], dim=1), 1, generator=generator)[:, 0]
            result["kept"] = bool(answer[0] == zero_for[0])
            if not result["kept"]:
                return result
            rewards = torch.zeros(T, B)
            returns = self.model.returns(rewards, result["values"])
            result.update({"rewards": rewards, "returns": returns})
        elif avoid is not None:  # Dave 17 Dec 2026: a penalised answer; each step scored on 1 - p(avoid)
            scores = [self.model.avoid_score(lg, avoid) for lg in logits]
            rewards = self.model.episode_rewards(scores, result["logits"].argmax(2))
            returns = self.model.returns(rewards, result["values"])
            result.update({"scores": torch.stack(scores), "rewards": rewards, "returns": returns})
        elif y is None:
            if collect:
                cat = lambda a: torch.cat(a) if a[0] is not None else None
                result["deferred"] = (inputs, windows, contexts, samples, log_p_old, cat(active_a), cat(active_c))
            return result
        else:
            scores = [self.model.step_score(lg, y) for lg in logits]
            rewards = self.model.episode_rewards(scores, result["logits"].argmax(2))
            returns = self.model.returns(rewards, result["values"])
            result.update({"scores": torch.stack(scores), "rewards": rewards, "returns": returns})
        if learn and defer:
            result["deferred"] = (inputs, windows, contexts, samples, log_p_old, returns.detach())
            if active_a[0] is not None:
                self.recruited += self.model.recruit(keys_a, active_a, keys_c, active_c)
            self.episodes += 1
        elif learn:
            active = active_a[0].repeat(T, 1) if fixed_key and active_a[0] is not None else None  # step-major rows
            cells = (torch.cat(active_a).unique(), torch.cat(active_c).unique()) if self.momentum_active else None
            self._update(inputs, windows, contexts, samples, log_p_old, values, returns, active, cells)
            if active_a[0] is not None:
                self.recruited += self.model.recruit(keys_a, active_a, keys_c, active_c)
            self.episodes += 1
        return result

    def _update(self, inputs, windows, contexts, samples, log_p_old, values, returns, active=None, cells=None):
        """cells: (actor cells, critic cells) active in the episode, for momentum_active."""
        cfg = self.model.config
        v = torch.stack(values)                       # [T, B], with grads
        advantage = (returns - v.detach())            # [T, B]
        log_p_old = torch.stack(log_p_old)
        inp, win, smp = torch.cat(inputs), torch.cat(windows), torch.cat(samples)
        ctx = torch.cat(contexts) if contexts[0] is not None else None
        stats = {"advantage": float(advantage.mean()), "advantage_abs": float(advantage.abs().mean()),
                 "return_0": float(returns[0].mean()), "value_0": float(v[0].detach().mean())}
        for k in range(cfg.actor_updates):
            log_p = self.model.actor_log_p(inp, win, smp, ctx, active=active)
            loss = self.model.actor_loss(log_p, log_p_old.flatten(), advantage.flatten())
            if k == 0:
                critic_loss = self.model.critic_loss(v.flatten(), returns.flatten())
                stats.update({"actor_loss": float(loss), "critic_loss": float(critic_loss)})
                loss = loss + critic_loss
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            if k == 0 and self.grad_stats:
                for name, params in self.param_groups.items():
                    stats[f"grad_{name}"] = float(torch.sqrt(sum(((p.grad ** 2).sum() for p in params
                                                                  if p.grad is not None), torch.tensor(0.0))))
            if cells is None:
                self.opt.step()
            else:
                self._step_active(*cells)
        self.last_update = stats

    def td_update(self, deferred, returns):
        """Cue-delay v2 (Dave 7 Dec 2026): one actor-critic update on a collected episode (episode(collect=True)) with
        returns [T, B] supplied by the caller (the stream reward and the bootstrapped value of the next stream step).
        The critic values are recomputed from the stored inputs (the STM may have learnt since the episode ran); the
        advantage is returns - V; the actor loss as _update (clipped surrogate, actor_updates passes)."""
        inputs, windows, contexts, samples, log_p_old, act_a, act_c = deferred
        return self._collected_step(torch.cat(inputs), torch.cat(windows), torch.cat(samples),
                                    torch.cat(contexts) if contexts[0] is not None else None,
                                    torch.stack(log_p_old).flatten(), returns.flatten(), act_a, act_c)

    def _collected_step(self, inp, win, smp, ctx, log_p_old, target, act_a, act_c, advantage=None):
        """One actor-critic update on collected steps (rows step-major): the critic is recomputed from the stored
        inputs and regresses on `target`; the actor's advantage is `advantage` if given, else target - V."""
        cfg = self.model.config
        stats = {}
        for k in range(cfg.actor_updates):
            if k == 0:
                v = self.model.do_critic(inp, ctx, active=act_c)[0]
                adv = target - v.detach() if advantage is None else advantage
            log_p = self.model.actor_log_p(inp, win, smp, ctx, active=act_a)
            loss = self.model.actor_loss(log_p, log_p_old, adv)
            if k == 0:
                critic_loss = self.model.critic_loss(v, target)
                stats = {"actor_loss": float(loss.detach()), "critic_loss": float(critic_loss.detach()),
                         "value_0": float(v[0].detach()), "return_0": float(target[0]),
                         "advantage_abs": float(adv.abs().mean())}
                loss = loss + critic_loss
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        self.last_update = stats
        return stats

    @staticmethod
    def window_of(encodings, k, size, batch=1):
        """The window vector of stored encodings (most recent first; empty slots zero) [batch, k * size], or None
        with k = 0 (no history)."""
        if not k:
            return None
        encodings = list(encodings)
        return torch.cat(encodings + [torch.zeros(batch, size)] * (k - len(encodings)), dim=1)

    def encoding_size(self):
        return self.model.encoded_size + self.model.config.num_classes

    @torch.no_grad()
    def rollout(self, xs, k, rollouts, burn_in=0):
        """Episodic mode (cue-delay v3, Dave 8 Dec 2026): `rollouts` independent re-simulations, in one batch, of a
        stored image sequence xs (list of [1, ...]) under the current policy. Each image is one ordinary episode
        (self.steps thinking steps) with the window of the last k final encodings of THIS rollout (regenerated, not the
        stored live ones); its final encoding then enters the window, so the images form one unrolled MDP. The first
        burn_in images act with the policy mean and are not collected (the window starts empty, unlike the live
        stream); the rest sample their biases and are collected. Returns (steps, final logits [rollouts, C]): steps is
        one episode(collect=True) record per collected image, each [rollouts, ...] per thinking step."""
        encs = collections.deque(maxlen=k)
        steps, res = [], None
        for i, x in enumerate(xs):
            xb = x.expand(rollouts, *x.shape[1:])
            w = self.window_of(encs, k, self.encoding_size(), rollouts)
            learn = i >= burn_in
            res = self.episode(xb, window=w, sample=learn, collect=learn)
            if learn:
                steps.append(res["deferred"])
            encs.appendleft(res["final_encoding"])
        return steps, res["logits"][-1]

    def rollout_update(self, steps, returns, keep=None, std_floor=1e-3):
        """One update on a group of rollouts of one sequence (rollout()): returns [S, G] per collected thinking step
        (S = images x steps, in order) and rollout; keep: optional [G] bool, the rollouts whose outcome is known.
        The actor's advantage is group-normalised per step ((G - group mean) / max(std, floor)); with fewer than 2
        kept rollouts it is 0 (the critic still learns). The critic regresses on the returns."""
        G = returns.shape[1]
        flat = lambda i: [t for st in steps for t in st[i]]          # per thinking step, each [G, ...]
        inp, win, smp = torch.cat(flat(0)), torch.cat(flat(1)), torch.cat(flat(3))
        ctx = torch.cat(flat(2)) if steps[0][2][0] is not None else None
        log_p_old = torch.stack(flat(4)).flatten()
        act_a = torch.cat([st[5] for st in steps]) if steps[0][5] is not None else None
        act_c = torch.cat([st[6] for st in steps]) if steps[0][6] is not None else None
        keep = torch.ones(G, dtype=torch.bool) if keep is None else keep
        r = returns[:, keep]
        if r.shape[1] >= 2:
            adv = (r - r.mean(1, keepdim=True)) / r.std(1, keepdim=True).clamp(min=std_floor)
        else:
            adv = torch.zeros_like(r)
        rows = keep.repeat(returns.shape[0])                          # step-major rows of the kept rollouts
        sel = lambda t: None if t is None else t[rows]
        return self._collected_step(inp[rows], win[rows], smp[rows], sel(ctx), log_p_old[rows], r.flatten(),
                                    sel(act_a), sel(act_c), advantage=adv.flatten())

    def group_update(self, deferred, std_floor=1e-3):
        """One update on a group of deferred episodes (see the module docstring). The critic values are recomputed
        from the stored inputs (the parameters may have changed since the episodes ran)."""
        if self.momentum_active:
            raise NotImplementedError("momentum_active with group updates")
        cfg = self.model.config
        T = len(deferred[0][0])

        def cat(k):  # step-major over the group: [T * G, ...]
            return torch.cat([torch.cat([d[k][t] for d in deferred]) for t in range(T)])
        inp, win, smp = cat(0), cat(1), cat(3)
        ctx = cat(2) if deferred[0][2][0] is not None else None
        log_p_old = cat(4)
        returns = torch.cat([d[5] for d in deferred], dim=1)       # [T, G]
        G = returns.shape[1]
        std = returns.std(dim=1, keepdim=True).clamp(min=std_floor) if G > 1 else torch.ones(T, 1)
        advantage = (returns - returns.mean(dim=1, keepdim=True)) / std
        stats = {"advantage": float(advantage.mean()), "advantage_abs": float(advantage.abs().mean()),
                 "return_0": float(returns[0].mean()), "group_return_std": float(returns[0].std()) if G > 1 else 0.0}
        for k in range(cfg.actor_updates):
            log_p = self.model.actor_log_p(inp, win, smp, ctx)
            loss = self.model.actor_loss(log_p, log_p_old, advantage.flatten())
            if k == 0:
                v = self.model.do_critic(inp, ctx)[0].reshape(-1)
                critic_loss = self.model.critic_loss(v, returns.flatten())
                stats.update({"actor_loss": float(loss), "critic_loss": float(critic_loss),
                              "value_0": float(v[:G].detach().mean())})
                loss = loss + critic_loss
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            if k == 0 and self.grad_stats:
                for name, params in self.param_groups.items():
                    stats[f"grad_{name}"] = float(torch.sqrt(sum(((p.grad ** 2).sum() for p in params
                                                                  if p.grad is not None), torch.tensor(0.0))))
            self.opt.step()
        self.last_update = stats

    def _cell_masks(self, sparse_model, cells):
        """{parameter: bool mask (broadcastable)} of a sparse model's per-cell parameters for `cells` (see class doc)."""
        dense = sparse_model.get_model(0)
        F, L = dense.config.hidden_size_factor, dense.config.layers
        unit = torch.zeros(dense.config.hidden_size, dtype=torch.bool)
        unit[(cells[:, None] * F + torch.arange(F)).flatten()] = True    # hidden units of the cells
        masks = {}
        for l, fc in enumerate(dense.layers):
            hidden = l < L - 1
            rows = unit[:, None] if hidden else torch.ones(fc.out_features, 1, dtype=torch.bool)
            cols = unit[None, :] if l > 0 else torch.ones(1, fc.in_features, dtype=torch.bool)
            masks[fc.weight] = rows & cols
            if fc.bias is not None and hidden:
                masks[fc.bias] = unit
        return masks

    @torch.no_grad()
    def _step_active(self, actor_cells, critic_cells):
        """SGD with momentum on the active cells only (momentum_active). Same arithmetic as torch.optim.SGD (no
        dampening, nesterov or weight decay) on the parameters it updates; the others keep weights and buffers."""
        masks = {**self._cell_masks(self.model.model_actor, actor_cells),
                 **self._cell_masks(self.model.model_critic, critic_cells)}
        for group in self.opt.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                buf = self.buffers.get(p)
                mask = masks.get(p)
                if mask is None:   # shared parameter: plain SGD step
                    if buf is None:
                        buf = self.buffers[p] = p.grad.detach().clone()
                    else:
                        buf.mul_(self.momentum).add_(p.grad)
                    p.add_(buf, alpha=-self.lr)
                    continue
                if buf is None:
                    buf = self.buffers[p] = torch.zeros_like(p)
                buf.copy_(torch.where(mask, buf * self.momentum + p.grad, buf))
                p.add_(torch.where(mask, buf, torch.zeros_like(buf)), alpha=-self.lr)

    def param_vector(self, group):
        """A detached flat copy of a parameter group (diagnostics: weight change between two points)."""
        return torch.cat([p.detach().flatten() for p in self.param_groups[group]]).clone()

    def num_values(self):
        return self.model.num_values()
