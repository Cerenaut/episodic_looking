# Episodic looking: using reinforcement learning to bias perception enhances few-shot and continual learning with protection from forgetting

David Rawlinson and Gideon Kowadlo, Cerenaut. Preprint: [arXiv:2610.38577](https://arxiv.org/abs/2610.38577).

![Architecture of the CLS model with an RL short-term memory](docs/architecture.png)

**Above (Figure 3 of the paper).** The proposed complementary learning system. The short-term memory (RL-STM, top) is an
advantage actor-critic with sparse hidden layers. Its actor emits a multiplicative bias that gates the residual
stream of the long-term memory (LTM, bottom), a frozen ResNet-18, after its second stage. Over an episode, the STM's
context buffer accumulates its previous bias, the LTM's encoding after the bias, and the LTM's classification logits.
The STM is rewarded for a bias that improves the LTM's classification, and the output is always the LTM's.

## The idea

Models that generalise and models that keep adapting to recent input with changing statistics pull against each
other: few-shot and continual learning bias or disrupt learned representations, which harms generalisation. This work
takes a complementary learning system (CLS) approach, in which a short-term memory (STM) **delegates generalisation**
to a slow, statistical long-term memory (LTM). It does so by working in a space of robust, generalised perceptions
that the LTM produces. With that separation, the STM can concentrate on memorising recent input and on avoiding
interference between memories.

The STM does this by **active perception**: rather than classifying the input itself, it biases how the LTM perceives
it. Each CIFAR-100 image is observed over an episode of 8 steps. At each step the STM sees the LTM's encoding,
logits and the current bias, emits a new bias, and is rewarded by the change in the LTM's classification. Unlike most
CLS models, the STM does not help the LTM learn: the LTM serves the STM, which is the primary actor.

Because it learns from reward, the RL-STM needs no target labels, no differentiable task loss, no label-routed
updates and no signal of phase changes. Every model in the comparison is phase-blind, but each of the others needs
at least one of the rest.

## What was tested

- **Data:** CIFAR-100. The LTM is pre-trained for 13 epochs on fine classes 1 and 2 of all 20 coarse classes, and then
  frozen. Experiments use the unseen fine classes 3, 4 and 5 of a pair of coarse classes. The classifier stays 20-way,
  so each experiment is a binary problem with a 50% chance level.
- **Four coarse-class pairs:** A (aquatic mammals vs fish), B (flowers vs food containers), C (electrical devices vs
  furniture) and D (reptiles vs small mammals).
- **Continual learning (domain-incremental):** one new fine class per phase, three phases, in three class orders.
- **Few-shot learning:** N = 1 to 400 images of a new fine class per coarse class, on pair A.
- **Models.** All STM variants read the same frozen LTM:
  - **RL-STM**, the proposed model;
  - a **sparse supervised STM**, the same network trained to classify directly, without RL;
  - **FlyModel** and **SDMLP**, published continual learners;
  - a **linear probe** and **nearest class mean (NCM)**, the standard reference heads;
  - **LTM-only fine-tuning**, the baseline.

  Every model learns online, and none uses replay.

## Results

- **All the STM variants forget less than LTM-only fine-tuning,** whose forgetting is the largest of any model
  (0.160, mean over the four pairs).
- **Overall accuracy in continual learning is comparable to fine-tuning but below the best heads.** SDMLP has the
  highest (0.813), closely followed by NCM and FlyModel (0.808, 0.807). The RL-STM reaches 0.780, close to LTM-only
  fine-tuning (0.784), but behaves quite differently: it forgets about as little as SDMLP (0.046 against 0.040), and
  learns a little less.
- **The RL-STM shows strong forward transfer:** +0.190, against +0.136 for the linear probe and +0.348 for fine-tuning.
  The other STM variants range from −0.006 to +0.012.
- **Few-shot learning generalises well.** On pair A, with N ≥ 16 images, the RL-STM is the most accurate model on the
  trained class after LTM-only fine-tuning (0.781, 0.804, 0.814 at N = 16, 64, 400), while keeping what it knew of
  the pre-trained classes. With a single image (N = 1), it struggles.
- **The episode matters.** Most of the accuracy and bias comes from the first forward pass, and the rest of the
  8-step episode adds about 5% accuracy. The STM adapts its bias to refine the LTM's output, rather than emitting a
  constant learned bias.
- **The limit is the frozen LTM's representation.** In pair A, almost all the forgetting is sharks relabelled as
  dolphins or whales, or the reverse. Their sparse masks overlap almost as much as two images of the same class do.
  In preliminary tests with a fully converged LTM (40 epochs of pre-training), the RL-STM did worse overall,
  which suggests that the LTM's representational plasticity matters.

![Continual learning, per test set](docs/continual_per_set.png)

**Above (Figure 6 of the paper).** Test-set accuracy during continual learning for LTM-only fine-tuning, the RL-STM, the
sparse supervised STM and NCM, on each pair (rows): the pre-trained fine classes 1 and 2, and the classes learnt
first, second and third. Fine-tuning learns the current class most completely, but forgets a lot. The RL-STM learns
less but forgets much less. NCM forgets least, but learns less than the LTM.

Continual learning, mean over pairs A to D (Table 3 of the paper; per-pair results are in the paper):

| Model | ACC | LA | BWT | BWT<sub>0</sub> | FWT | Forgetting |
|---|---|---|---|---|---|---|
| RL-STM | 0.780 | 0.789 | −0.043 | +0.049 | +0.190 | 0.046 |
| Sparse supervised STM | 0.759 | 0.817 | −0.100 | −0.102 | −0.006 | 0.101 |
| Linear probe | 0.799 | 0.821 | −0.060 | +0.005 | +0.136 | 0.064 |
| NCM | 0.808 | 0.796 | −0.021 | −0.032 | −0.003 | 0.023 |
| FlyModel | 0.807 | 0.789 | **−0.013** | −0.029 | +0.012 | **0.015** |
| SDMLP | **0.813** | 0.819 | −0.040 | −0.045 | +0.003 | 0.040 |
| LTM-only fine-tuning | 0.784 | **0.900** | −0.160 | +0.124 | +0.348 | 0.160 |

ACC: final average accuracy over the four test sets. LA: accuracy on each fine class at the end of its own phase.
BWT: change on fine classes 3 to 5 from the end of their phase to the end of the run. BWT<sub>0</sub>: change on the
pre-trained fine classes 1 and 2 over the run. FWT: gain on a class before its own phase. Forgetting: the largest drop
of a learnt class from its best at a phase boundary.

**Next steps.** The paper concludes that the LTM must also be updated, by replaying STM memories to it
(consolidation). It proposes a further condition in which samples arrive as a single correlated stream, as for a
single mobile robot. That work continues in [Cerenaut/i_want_it_all](https://github.com/Cerenaut/i_want_it_all).

## Repository layout

| Path | Contents |
|---|---|
| `pretrain_ltm.py` | Pre-trains the ResNet-18 LTM on fine classes 1 and 2 of all coarse classes, saving a checkpoint after every epoch. |
| `cifar_main_stm_training.py` | The RL-STM: STM pre-training, then continual or few-shot training. |
| `cifar_main_head_baselines.py` | The other STM variants on the frozen LTM: `--method {stm,linear,ncm,flymodel,sdmlp}` (`stm`: the sparse supervised STM). |
| `cifar_main_ltm_fine_tuning.py` | LTM-only fine-tuning. |
| `run_v2.sh` | The launcher used for the paper's final runs: one resumable unit per call (below). |
| `final_heads_v2.sh`, `final_ltm_v2.sh` | The final runs of the heads and of LTM-only fine-tuning, at their selected settings. |
| `eval_pretrained_baseline.py` | The pre-trained LTM's accuracy before continual training (the reference for BWT<sub>0</sub> and FWT). |
| `metrics_v2.py` | The results tables from the `runs_v2/` tree. |
| `plot_comparison.py`, `plot_method_comparison.py`, `plot_exposures.py` | Comparison figures, and accuracy against a common exposure axis. |
| `analyze_stm_inspectability.py` | Analyses of the STM's bias (mask overlap, selectivity, lesions, steering, probes) on an STM checkpoint. |
| `environment/cifar/` | The CIFAR-100 dataset, RL environment, agent and model. |
| `agent/episodic_agent.py` | The base class that sets up the RL loop. |
| `model/sparse/` | The sparse activation model used in the STM. |
| `checks/` | Checks: few-shot subsets, train/validation split leakage, and running an unseeded script under a fixed seed. |
| `sky/` | Launchers for running units on RunPod through SkyPilot. |
| `*.ipynb` | The original notebooks: LTM pre-training and evaluation, results plots, and a minimal test of the sparse distributed memory. |

The other `run_*.sh` scripts are the queues and sweeps used while developing and selecting the settings. The code
also supports settings and variants not in the paper: single-stream learning with a minibatch of one, and a
gradient-trained STM (`actor`).

## Running the experiments

**Setup.** Install the requirements (`pip install -r requirements.txt`). The code runs on CUDA, Apple MPS or CPU.

**Data.** Download the [CIFAR-100 python version](https://www.cs.toronto.edu/~kriz/cifar.html) and unpack it next to
the repository, as `../cifar-100-python`.

**1. Pre-train the LTM.** Checkpoints go to `../cifar_100_pretrain/`, one per epoch:

    python pretrain_ltm.py --epochs 40

The paper uses the checkpoint after 13 epochs (`cifar_100_subclasses_12_e13.pth`). The 40-epoch one is the prolonged
pre-training ablation (`LTM=e40` below).

**2. Run units with `run_v2.sh`.** Each call runs one resumable unit into
`runs_v2/<setting>/<model>/pair<a>_<b>/seed<k>/<unit>/`, with the paper's protocol (a validation split of 100 images
per class, and the budgets in the script's header). Coarse classes are numbered from 0 in the code, so pair A is
`"0 1"`, B `"2 3"`, C `"5 6"` and D `"15 16"`. Set `PY` to your Python interpreter.

    PY=python bash run_v2.sh pretrain  rl  "0 1" 1            # STM pre-training (needed by every RL-STM unit)
    PY=python bash run_v2.sh baseline  rl  "0 1" 1            # its accuracy before continual training
    PY=python bash run_v2.sh baseline  ltm "0 1" 0            # the same for the LTM (one per pair)
    PY=python bash run_v2.sh continual rl  "0 1" 1 "3 4 5"    # continual learning, one class order
    PY=python bash run_v2.sh fewshot   ncm "0 1" 1 3 16       # few-shot, fine class 3, 16 images

Models: `rl` (the RL-STM), `stm` (the sparse supervised STM), `linear`, `ncm`, `flymodel`, `sdmlp` and `ltm` (LTM-only
fine-tuning). Environment variables override the budgets and other settings (`EPOCHS`, `LR`, `LTM=e40`, and others;
see the header). `DRY=1` prints the command without running it. A finished unit is skipped, so a launcher can simply
be run again.

**3. The final runs.** `final_heads_v2.sh` and `final_ltm_v2.sh` run every head and LTM-only unit at the selected
settings. The RL-STM and sparse supervised STM units are run with `run_v2.sh` in the same way, one unit per seed,
class order or fine class.

**4. Tables and figures.**

    python metrics_v2.py --runs runs_v2 --format md     # the results tables

The figures come from `plot_comparison.py`, `plot_method_comparison.py` and `plot_exposures.py`; each script's
docstring gives its inputs.

## Licence

See `LICENSE`.
