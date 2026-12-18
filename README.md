# Episodic looking: using reinforcement learning to control perception enables continual, streaming, online learning without forgetting

David Rawlinson and Gideon Kowadlo, Cerenaut. Preprint: [arXiv:2610.38577](https://arxiv.org/abs/2610.38577).

![CLS/STM model against the ResNet-18 LTM in continual learning](docs/hero_continual.png)

**Above (Figure 1 of the paper).** Continual learning on one CIFAR-100 coarse-class pair. Both models start from the
same pre-trained ResNet-18, then train on fine classes 3, 4 and 5 in turn, one phase each (grey bars: phase changes).
The lines show accuracy on each fine class's test set; "12" is the pre-trained fine classes 1 and 2. With the episodic short-term memory (STM, left), accuracy on
every class stays high through each change of phase. Fine-tuning the ResNet-18 on its own (right) gains on the
class being trained and loses on the others. The dashed red line is the pre-trained LTM's accuracy on fine classes
3 to 5 before any continual training.

## The idea

A model generalises by capturing statistical regularities, and doing so entangles its latent variables. A large
update driven by a few recent samples then damages what it knew about older ones. A model that stores samples
independently avoids that interference, but cannot generalise. This work does not ask every part of the model to
generalise. It splits the model into a complementary learning system (CLS):

- a slow, statistical **long-term memory (LTM)**: a ResNet-18 pre-trained on CIFAR-100 and then frozen, which does
  the generalising and always produces the output;
- a fast, sparse, episodic **short-term memory (STM)**, which gives up generalisation in exchange for learning
  without interference.

Unusually for a CLS, the STM is the primary actor and the LTM serves it, through **active perception**. The STM
watches the LTM's latent states and emits a multiplicative bias that gates the LTM's residual stream. It learns how to
make the LTM perceive each input, so that new inputs come out in stable, familiar, generalised terms. The STM is an
A2C reinforcement learner, rewarded when its bias improves the LTM's classification. A gradient-trained variant of the
same architecture (the "differentiable actor") is also tested.

The target setting is a single agent, such as a mobile robot, learning online from one stream of correlated
experience: no task boundaries, a minibatch of one, and no store of past experience to replay.

## What was tested

- **Continual learning** (domain-incremental). The LTM is pre-trained on fine classes 1 and 2 of all 20 coarse
  classes. Each run then trains on fine classes 3, 4 and 5 of one coarse-class pair, one phase each, in three orders.
  The label set does not grow. Four coarse-class pairs are used.
- **Single-stream learning**: one fine class at a time with a minibatch of one.
- **Few-shot learning**: a new fine class from 1 to 400 images per coarse class.
- **Comparisons**: LTM-only fine-tuning (the non-CLS reference), and four heads trained on the same frozen LTM
  features: a linear probe, nearest class mean (NCM), FlyModel and SDMLP. Each head is itself a fast learner on top
  of a slow, generalising LTM, so they are other ways of building the STM rather than rival baselines.

## Results

Results are from the revised version of the paper (October 2026).

- **The CLS/STM model avoids catastrophic interference.** In continual learning, its accuracy on the pre-trained
  fine classes stays close to its starting level through prolonged training on new classes, and never drops below
  60% in any experiment. After all phases it ends with good accuracy (above 70%) on every fine class in almost every
  run. LTM-only fine-tuning typically drops most other classes to chance when the training class changes, and ends
  with good accuracy on only one or two.
- **Generalisation and transfer are comparable to, or better than, the ResNet-18 alone.** Despite the STM not
  generalising by itself, the combined model transfers between fine classes. Its accuracy is often comparable to the
  LTM's when the LTM is trained and evaluated on a single fine class.
- **Freezing the encoder is a large part of the effect.** Heads trained on the same frozen LTM features avoid the
  collapse too, and nearest class mean reaches the highest final accuracy (table below). What distinguishes the
  CLS/STM model is that it keeps improving during continual learning: its accuracy on the pre-trained classes rises
  (BWT<sub>0</sub>), and it gains on classes before their own phase (FWT), where the heads are flat or decline.
- **The reinforcement-trained STM is slow per exposure.** It needs tens of thousands of exposures to reach accuracy
  that fine-tuning and the heads reach within one or two thousand. The gradient-trained variant is as fast per
  exposure as the heads, but forgets more over a class sequence. No configuration tested has both speed and retention.
- **Single-stream learning (minibatch 1):** the CLS/STM model tolerates single-sample, correlated input. The LTM-only
  baseline becomes unstable, partly through batch-normalisation drift.
- **Few-shot learning, at a matched budget of 12,000 exposures:** with 16 images per coarse class, the
  gradient-trained variant is level with the best head on the new class, and within 0.01 of the best on the average
  over all four test sets. The reinforcement-trained STM had barely begun to learn the class at this budget.

Continual-learning metrics on coarse classes 0 and 1 (aquatic mammals and fish), with one shared frozen LTM,
averaged over class orders and seeds:

| Model | ACC | LA | BWT | BWT<sub>0</sub> | FWT | Forgetting |
|---|---|---|---|---|---|---|
| CLS/STM, RL (original loop) | 0.695 | 0.724 | −0.093 | +0.072 | +0.145 | 0.095 |
| CLS/STM, RL (corrected loop) | 0.765 | 0.805 | −0.084 | +0.034 | +0.182 | 0.086 |
| CLS/STM, differentiable actor | 0.727 | 0.841 | −0.180 | −0.096 | +0.120 | 0.180 |
| LTM-only fine-tuning | 0.684 | **0.884** | −0.265 | **+0.083** | **+0.314** | 0.265 |
| Linear probe | 0.712 | 0.874 | −0.234 | −0.165 | +0.122 | 0.234 |
| NCM | **0.794** | 0.749 | **+0.013** | −0.022 | +0.016 | **−0.005** |
| FlyModel | 0.743 | 0.750 | −0.065 | −0.081 | +0.010 | 0.065 |
| SDMLP | 0.755 | 0.847 | −0.154 | −0.145 | −0.002 | 0.154 |

ACC: final average accuracy over the four test sets. LA: accuracy on each class at the end of its own phase. BWT:
change on fine classes 3 to 5 from the end of their phase to the end of the run. BWT<sub>0</sub>: change on the
pre-trained fine classes 1 and 2 over the run. FWT: gain on a class before its own phase.

The follow-up work, on learning from a single correlated stream with an RL short-term memory that steers a
transformer LTM, is in [Cerenaut/i_want_it_all](https://github.com/Cerenaut/i_want_it_all).

## Repository layout

| Path | Contents |
|---|---|
| `pretrain_ltm.py` | Pre-trains the ResNet-18 LTM on fine classes 1 and 2 of all coarse classes, saving a checkpoint after every epoch. |
| `cifar_main_stm_training.py` | The CLS/STM model: STM pre-training, then continual, single-stream or few-shot training (`--actor-training differentiable` for the gradient-trained variant). |
| `cifar_main_ltm_fine_tuning.py` | LTM-only fine-tuning in the same settings. |
| `cifar_main_head_baselines.py` | The frozen-encoding heads: `--method {linear,ncm,flymodel,sdmlp}`. |
| `run_v2.sh` | The launcher used for the paper's final runs: one resumable unit per call (below). |
| `final_heads_v2.sh`, `final_ltm_v2.sh` | The final runs of the heads and of LTM-only fine-tuning, at their selected settings. |
| `eval_pretrained_baseline.py` | The pre-trained LTM's accuracy before continual training (the reference for BWT<sub>0</sub> and FWT). |
| `metrics_v2.py` | The paper's results tables from the `runs_v2/` tree. |
| `plot_comparison.py`, `plot_method_comparison.py`, `plot_exposures.py` | The comparison figures, and accuracy against a common exposure axis. |
| `analyze_stm_inspectability.py` | Analyses of the STM's bias (mask overlap, selectivity, lesions, steering, probes) on an STM checkpoint. |
| `environment/cifar/` | The CIFAR-100 dataset, RL environment, agent and model. |
| `agent/episodic_agent.py` | The base class that sets up the RL loop. |
| `model/sparse/` | The sparse activation model used as the STM. |
| `checks/` | Checks: few-shot subsets, train/validation split leakage, and running an unseeded script under a fixed seed. |
| `sky/` | Launchers for running units on RunPod through SkyPilot. |
| `*.ipynb` | The original notebooks: LTM pre-training and evaluation, results plots, and a minimal test of the sparse distributed memory. |

The other `run_*.sh` scripts are the queues and sweeps used while developing and selecting the settings.

## Running the experiments

**Setup.** Install the requirements (`pip install -r requirements.txt`). The code runs on CUDA, Apple MPS or CPU.

**Data.** Download the [CIFAR-100 python version](https://www.cs.toronto.edu/~kriz/cifar.html) and unpack it next to
the repository, as `../cifar-100-python`.

**1. Pre-train the LTM.** Checkpoints go to `../cifar_100_pretrain/`, one per epoch:

    python pretrain_ltm.py --epochs 40

The paper's experiments use the checkpoint after 13 epochs (`cifar_100_subclasses_12_e13.pth`). The 40-epoch one is
the fully converged control (`LTM=e40` below).

**2. Run units with `run_v2.sh`.** Each call runs one resumable unit into
`runs_v2/<setting>/<model>/pair<a>_<b>/seed<k>/<unit>/`, using the paper's protocol: a validation split of 100
images per class, evaluation over every test and validation image, and the budgets in the script's header. Set `PY`
to your Python interpreter.

    PY=python bash run_v2.sh pretrain  rl  "0 1" 1            # STM pre-training (needed by every STM unit)
    PY=python bash run_v2.sh baseline  rl  "0 1" 1            # its accuracy before continual training
    PY=python bash run_v2.sh baseline  ltm "0 1" 0            # the same for the LTM (one per pair)
    PY=python bash run_v2.sh continual rl  "0 1" 1 "3 4 5"    # continual learning, one class order
    PY=python bash run_v2.sh stream    ncm "0 1" 1 3          # single-stream, fine class 3
    PY=python bash run_v2.sh fewshot   ltm "0 1" 1 3 16       # few-shot, fine class 3, 16 images

Models: `rl` and `actor` (the STM, reinforcement-trained or gradient-trained), `linear`, `ncm`, `flymodel`, `sdmlp`
(the heads) and `ltm` (LTM-only fine-tuning). Environment variables override the budgets and other settings
(`EPOCHS`, `LR`, `LTM=e40`, and others; see the header). `DRY=1` prints the command without running it. A finished
unit is skipped, so a launcher can simply be run again.

**3. The final runs.** `final_heads_v2.sh` and `final_ltm_v2.sh` run every head and LTM-only unit at the selected
settings. The STM units are run with `run_v2.sh` in the same way, one unit per seed, class order or fine class.

**4. Tables and figures.**

    python metrics_v2.py --runs runs_v2 --format md     # the results tables

The figures come from `plot_comparison.py`, `plot_method_comparison.py` and `plot_exposures.py`; each script's
docstring gives its inputs.

## Licence

See `LICENSE`.
