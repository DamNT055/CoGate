# CoGate

Code for CoGate, a method for semi-supervised decentralized federated learning, and for every
experiment of the accompanying paper (under review): the main grid, the ablations, the topologies, the
mechanism diagnostics and the cost measurement. The SemiDFL baseline runs from the same code.

<p align="center"><img src="assets/concept.png" width="100%" alt="Self-admission spreads a wrong label over the graph; CoGate's teacher vote stops it"></p>

In decentralized federated learning with scarce labels and non-IID data, a wrong pseudo-label built
on a label-free client's own prediction reinforces itself and spreads through mixing. CoGate has two
parts:

- **Consensus-Gated Supervision (CGS).** A client admits a pseudo-label only if it is confident and
  its two views agree. A label-free client also needs all its teachers (the neighbors that hold
  labels) to name the same class, and weights the label by their agreement. Each admitted label is a
  **client-Bayes target**, which divides out the class bias the models share, estimated by gossiping
  the clients' predicted class marginals, but keeps the client's own prior.
- **Spectral-Gram Mixing (SGM).** The classifiers are mixed with a blend of two matrices: a
  Gram-minimizing matrix computed from sketches of the clients' updates, which aligns the updates,
  and the fastest-mixing (FDLA) matrix of the graph, which guarantees contraction.

## Contents

```
main.py                    runs one experiment: worker processes, mixing, evaluation, checkpoints
config.py                  command-line options and fixed constants
cogate/
  client.py                a client: local round, pseudo-label scan, generator training, evaluation
  admission.py             CGS: two-view target, client-Bayes target, threshold, teacher vote
  marginal.py              gossip of the pooled class marginal
  mixing.py                SGM: sketched Gram program and FDLA base; SemiDFL's mixing
  teachers.py              neighbor teachers and the distillation loss of the KD configuration
  diffusion.py             the class-conditional diffusion generator (from SemiDFL)
  networks.py, data.py     classifiers (CNN, ResNet-18) and datasets
  diag.py                  per-round mechanism records (diagnostics variant)
utils/
  topology.py              the four graphs and each client's role (labeled, mixed, label-free)
  checkpoint.py, util.py   checkpoints and seeding
  dpm_solver_pytorch.py    DPM-Solver sampler (third-party, see NOTICE)
DFLSemi_data/              the partition index files the paper's runs read (see Data)
scripts/run_cogate.sh      one CoGate run (final configuration, or a variant)
scripts/run_semidfl.sh     one run of the SemiDFL baseline on the same code
scripts/paper_runs.txt     all 110 runs behind the paper's numbers, in named blocks
scripts/run_all.sh         runs that list, or one block of it
scripts/metric.py          the paper's metric from one log
scripts/summarize.py       your results next to the paper's, block by block
results/paper_results.csv  the paper's result for every run, recomputed from the original logs
```

## Setup

Tested with Python 3.9 on Linux and Windows. One CUDA GPU with 12 GB is enough; the paper used NVIDIA
A100 80 GB and RTX 4070/4090. Without a GPU the code falls back to the CPU, which is far too slow for
full runs (not tested beyond short checks).

```bash
conda create -n cogate python=3.9 -y && conda activate cogate
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

MNIST, Fashion-MNIST and CIFAR-10 are downloaded by torchvision into `./samples/` on the first run.
The scripts are bash; on Windows use Git Bash. On Linux, raise the open-file limit if a run stops with
`Too many open files` (`ulimit -n 20000`).

### Check the installation

A 5-round run takes a few minutes on one GPU. Write it to its own folder, so it is never mistaken for
a finished paper run:

```bash
OUT_ROOT=runs_check ROUNDS=5 bash scripts/run_cogate.sh mnist 0.1 0.1 42
python scripts/metric.py runs_check/cogate_mnist_a0.1_r0.1_s42_full/stdout.log --window 1
```

The run ends with a `=== Statistics ===` block in its log. The script's own metric line then reads
`INCOMPLETE: only 1 complete full-test rounds; need 10`, which is expected: the paper's metric needs
ten test rounds, and a 5-round run has one. The second command scores that one round and prints

```
rounds used : [5]  (10 clients)
metric      : <accuracy>% +- <std>%
```

## Running

```bash
bash scripts/run_cogate.sh  TASK ALPHA RATIO SEED [VARIANT]
bash scripts/run_semidfl.sh TASK ALPHA RATIO SEED [VARIANT]
```

| Argument | Values in the paper |
|---|---|
| `TASK` | `mnist` (CNN, 25 local steps per round), `fashion` (CNN, 50), `cifar10` (ResNet-18, 50) |
| `ALPHA` | Dirichlet concentration: `100` (near IID) or `0.1` (skewed) |
| `RATIO` | labeled share in percent: `0.5`, `0.1` (MNIST, Fashion-MNIST); `5`, `1` (CIFAR-10) |
| `SEED` | `42`, `43`, `44` |

Every run trains 10 clients on a 4-regular graph (2 labeled, 2 mixed and 6 label-free clients, as set
in `utils/topology.py`) for 500 rounds with batch size 10, learning rate 0.05 and momentum 0.9. Every
other setting of the paper is a default in `config.py`, which lists all options.

CoGate variants (`VARIANT`):

| Variant | Meaning | Block |
|---|---|---|
| `full` | final configuration (default) | main |
| `noteach` | without the teacher vote (label-free clients admit on the client gate alone) | ablations |
| `pooled` | pooled divisor instead of the client-Bayes target | ablations |
| `vote50` | half of the teachers instead of all | ablations |
| `nosgm` | without SGM (SemiDFL's mixing for the classifiers) | ablations |
| `kd` | earlier configuration with distillation from the neighbors | distillation |
| `lamf0` | SGM without the FDLA base | fdla-base |
| `topo3`, `topo4`, `topo5` | the three other graphs (Topologies 1, 2 and 3 of the paper) | topologies |
| `diag` | full configuration with per-round mechanism records (`diag.jsonl`) | diagnostics |
| `cost` | 50 rounds with the time of each step | cost |

The baseline accepts `full`, `topo3`, `topo4`, `topo5`, `diag` and `cost`.

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `ROUNDS` | `500` | number of rounds (the `cost` variant always runs 50) |
| `OUT_ROOT` | `runs` | folder that receives the run folders |
| `PYTHON` | `python` | Python interpreter |
| `EXTRA_FLAGS` | empty | options appended last, e.g. `"--stable_run true"` for a deterministic run |
| `CKPT_EVERY` | unset | save a checkpoint every that many rounds; rerunning the same command resumes |
| `CUDA_VISIBLE_DEVICES` | all GPUs | the GPU to use; all ten clients run in one process on the first visible GPU |

### Outputs

Each run writes `$OUT_ROOT/<method>_<task>_a<alpha>_r<ratio>_s<seed>_<variant>/`:

| File | Content |
|---|---|
| `stdout.log` | the full log: per-round losses, admission counts, thresholds, mixing weights, test accuracies, and the final `Statistics` block |
| `logs/` | the driver's own log file |
| `diag.jsonl` | `diag` variant only: one JSON record per line, for each round: admissions at the mixed and label-free clients (count, pseudo-label accuracy, teachers, class marginal), per-class recall, and the mixing error and contraction of the mixing matrices (see `cogate/diag.py`) |
| `ckpt/` | only with `CKPT_EVERY`: one folder per saved round |

At the end, the script prints the paper's metric: each client's accuracy on the full test set,
averaged over the last ten test rounds (a test every fifth round, so rounds 455 to 500), then the mean
and the standard deviation across clients. `python scripts/metric.py <stdout.log>` prints it for any
log.

## Reproducing the paper

`scripts/paper_runs.txt` lists the 110 runs in seven blocks:

| Block | Runs | What it gives |
|---|---|---|
| `main` | 72 | both methods on the 12 grid cells at seeds 42, 43, 44 |
| `ablations` | 24 | CoGate variants at three seeds |
| `distillation` | 2 | the earlier configuration with neighbor distillation |
| `fdla-base` | 1 | SGM without the FDLA base |
| `topologies` | 6 | both methods on the three other graphs, seed 42 |
| `diagnostics` | 2 | both methods with per-round mechanism records (CIFAR-10, α = 0.1, 5%, seed 43) |
| `cost` | 3 | 50-round timing runs |

```bash
bash scripts/run_all.sh                 # all 110 runs, one after the other
bash scripts/run_all.sh main            # one block
bash scripts/run_all.sh "" cifar10      # every run whose line contains "cifar10"
python scripts/summarize.py             # your main grid, ablations and topologies next to the paper's
```

`run_all.sh` skips runs whose log already has the final `Statistics` block, so it can be restarted.
`summarize.py` reads every finished run folder under `runs/` (`--runs` to change it) and leaves cells
that have not been run blank.

**Compute.** On one A100, a 500-round CIFAR-10 run takes about 11 h for CoGate and 7.5 h for the
baseline, a Fashion-MNIST run about 6 h, and an MNIST run, with half the local steps, less. The whole
list therefore needs several hundred GPU-hours (roughly 600 to 800 on an A100). For schedulers with a time limit, set `CKPT_EVERY=10`
and rerun the same command to resume from the last checkpoint.

## Data

`DFLSemi_data/dataset_<task>/<graph>/` holds the partition the paper's runs read, as index files into
the torchvision training set: `client_<id>_<ratio>_<alpha>_labeled.csv` and `..._unlabeled.csv`, one
comma-separated row of indices each (`<ratio>` in percent with one decimal, `<alpha>` with two). Folder
`01` is the graph of the main grid, `03`, `04` and `05` the graphs of the topology runs. Labeled
clients have only a labeled file, label-free clients only an unlabeled file, and mixed clients both.
Other label shares or concentrations need new index files in this format.

## Results

Client-averaged accuracy (%), mean over seeds 42, 43 and 44. SemiDFL is our rerun of the baseline with
this code, not the values its authors report; the margin is computed from unrounded accuracies.
`results/paper_results.csv` holds every run, with its seed, block, standard deviation across clients
and GPU.

| Dataset | α | Labels | SemiDFL | CoGate | Margin |
|---|---|---|---|---|---|
| MNIST | 100 | 0.5% | 93.61 | 94.01 | +0.40 |
| MNIST | 100 | 0.1% | 87.61 | 90.48 | +2.87 |
| MNIST | 0.1 | 0.5% | 86.53 | 89.35 | +2.83 |
| MNIST | 0.1 | 0.1% | 78.91 | 86.52 | +7.61 |
| Fashion-MNIST | 100 | 0.5% | 76.82 | 77.19 | +0.37 |
| Fashion-MNIST | 100 | 0.1% | 57.89 | 59.77 | +1.88 |
| Fashion-MNIST | 0.1 | 0.5% | 69.80 | 73.57 | +3.76 |
| Fashion-MNIST | 0.1 | 0.1% | 54.46 | 66.95 | +12.49 |
| CIFAR-10 | 100 | 5% | 68.50 | 68.50 | +0.00 |
| CIFAR-10 | 100 | 1% | 49.68 | 55.64 | +5.96 |
| CIFAR-10 | 0.1 | 5% | 52.58 | 61.22 | +8.64 |
| CIFAR-10 | 0.1 | 1% | 39.16 | 51.24 | +12.09 |

## Notes on reproducibility

- **Cleaned code, same computation.** This repository is a cleaned version of the code that
  produced the paper's logs: one module per part of the method, and the options of earlier experiments
  removed. In deterministic mode (`EXTRA_FLAGS="--stable_run true"`) we ran both versions on short
  traces of every configuration the scripts run (CoGate and its variants `noteach`, `pooled`, `vote50`,
  `nosgm`, `lamf0`, `kd`, `diag`, topology 4 with relays, α = 100 and CIFAR-10, and the baseline on
  MNIST, topology 4, CIFAR-10 and with diagnostics): every logged number of every round, from the
  training losses, admission counts, thresholds and probes to the mixing weights, generator
  accuracies, test accuracies and diagnostic records, is identical. A run stopped at a checkpoint and
  resumed also matches the uninterrupted run.
- **Not bitwise reproducible.** GPU kernels are not deterministic, so a rerun at the same seed
  differs. Two same-seed runs of the baseline differed by up to 2.34 points, which the paper uses as
  its threshold for run-to-run variation; compare seed means, not single runs.
- **Hardware.** All CoGate runs and the baseline's seed-44, topology, diagnostic and cost runs used
  A100 GPUs. The baseline's seed-42 and seed-43 grid runs come from RTX 4070/4090 GPUs and an earlier
  version of the code base (column `gpu` of `results/paper_results.csv`); the paper checks that the
  two machines agree.
- **Evaluation.** Before the last ten test rounds, the curves are scored on a fixed 512-image batch;
  the reported metric uses only the full test set.
- **Solvers.** `requirements.txt` pins the QP solvers, because SGM solves its mixing program with
  OSQP, then CLARABEL, then SCS, and a different solver could move the weights.

## License and acknowledgement

Apache License 2.0 (see `LICENSE` and `NOTICE`). The code builds on the official implementation of
SemiDFL ([Liu et al., AAAI 2025](https://arxiv.org/abs/2412.13589)), whose generator, neighbor
pseudo-labeling and baseline we keep, and uses [DPM-Solver](https://github.com/LuChengTHU/dpm-solver).
# CoGate
