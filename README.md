# Least-Squares Initialisation for Neural Network Compression

**Orion Stylianou** (University of Bristol), supervised by **Dr Yannis Pantazis**
(Institute of Applied and Computational Mathematics, FORTH). Summer 2026.

> Status: work in progress (see [To do](#to-do)). The code in `src/` is exactly the code that produced the results in `results/`.

## The idea

Train a deep *Teacher* network as usual. Then build a shallower *Student* and, instead of initialising it randomly,
fit its weights by **least squares** so that it reproduces part of the trained Teacher. The Student is then trained,
and compared with an identical network that started from a random initialisation.

- **Dense layers:** each Student weight matrix is fitted to a block of consecutive Teacher operations. An experiment is
  indexed by a tuple, e.g. `(2,3)`: the Student's first matrix imitates the Teacher's first 2 operations (W1, ReLU), and its
  second imitates the remaining 3 (W2, ReLU, W3). Method: [`docs/dense_ls_method.pdf`](docs/dense_ls_method.pdf).
- **Convolutional layers:** three stride-2 convolutions are collapsed into one convolution, applied after a fixed
  transform that moves spatial information into channels. The convolution is written as a matrix product, which turns it
  into the same least-squares problem. Method: [`docs/conv_ls_method.pdf`](docs/conv_ls_method.pdf).

The LaTeX source of both write-ups is in `docs/`. Implementation details that go beyond the general method
(e.g. the conv code solves a slightly regularised system instead of using the pseudoinverse) are documented in the code.

## Repository layout

```
docs/                      method write-ups (PDF + LaTeX) and Key.docx (indexing convention and Set definitions)
src/dense/mothership.py    runs any dense experiment from its tuple; produced most dense results
src/dense/old_Set_1.py     earlier runner; produced the 3HL->1HL (2,5), (4,3), (6,1) runs and two results.jsonl files
src/dense/*.py             report builders and a CIFAR-10 diagnostic
src/notebooks/             Set_1_v1.ipynb (the code of the 1HL->0HL and 2HL->0HL notebook runs) and Set_1_v2.ipynb
src/conv/                  conv_ls_experiment.py: the convolutional experiments
results/dense/             one folder per configuration: <dataset>/<activation>/Set_<k>/<N>HL--><M>HL/(tuple)/runs.csv
results/dense/summary.csv  mean and std of every configuration, plus the script that produced it
results/conv/              runs.csv and per-epoch learning curves for the two conv experiments
```

## Hyper-parameters

Dense "Sets" (all: SGD, no momentum, cross-entropy, no weight decay, batch size 64, teacher widths [256, 128, 64]):

| Set | Teacher LR | Student LR | Teacher epochs | Student epochs | Momentum | Used for |
|---|---|---|---|---|---|---|
| 1 | 0.01 | 0.01 | 20 | 20 | 0 | MNIST, FashionMNIST |
| 2 | 0.002 | 0.01 | 100 | 20 | 0 | not used in these results |
| 3 | 0.01 | 0.002 | 20 | 100 | 0 | MNIST, FashionMNIST |
| 4 | 0.01 | 0.01 | 100 | 100 | 0.9 | CIFAR-10 |

Conv experiments: SGD, learning rate 0.05, momentum 0.9, batch size 256, cross-entropy. Trial 1 used 15 Teacher epochs
and 10 fine-tuning epochs; trials 2-6 used 20 and 20. The two schedules are reported separately below.

## Results

All accuracies are test accuracies in %. "Gap" is LS-initialised Student final accuracy minus randomly initialised
Student final accuracy, in percentage points. Every number below averages only runs that used identical settings.

### Dense, run with `mothership.py` / `old_Set_1.py` (5 seeds per configuration, 820 runs)

Each row groups configurations with the same dataset, Set and depths, across ReLU, GELU and SiLU. Per-configuration
means and standard deviations are in [`results/dense/summary.csv`](results/dense/summary.csv).

| Dataset | Set | Teacher -> Student | Configurations | LS beats random | LS Student beats its Teacher | Range of mean gap (pp) |
|---|---|---|---|---|---|---|
| MNIST | 1 | 2HL -> 1HL | 11 | 11/11 | 9/11 | +0.27 to +0.62 |
| MNIST | 1 | 3HL -> 1HL | 18 | 14/18 | 9/18 | -0.44 to +0.59 |
| MNIST | 1 | 3HL -> 2HL (ReLU only) | 15 | 5/15 | 5/15 | -64.60 to +0.46 |
| MNIST | 3 | 2HL -> 1HL | 12 | 12/12 | 8/12 | +0.15 to +0.66 |
| MNIST | 3 | 3HL -> 1HL | 18 | 14/18 | 8/18 | -0.38 to +0.60 |
| FashionMNIST | 1 | 2HL -> 1HL | 12 | 12/12 | 12/12 | +0.56 to +1.30 |
| FashionMNIST | 1 | 3HL -> 1HL | 18 | 18/18 | 13/18 | +0.11 to +1.52 |
| FashionMNIST | 3 | 2HL -> 1HL | 12 | 12/12 | 12/12 | +0.77 to +1.40 |
| FashionMNIST | 3 | 3HL -> 1HL | 18 | 18/18 | 17/18 | +0.09 to +1.49 |
| CIFAR-10 | 4 | 2HL -> 1HL | 12 | 0/12 | 0/12 | -8.91 to -0.58 |
| CIFAR-10 | 4 | 3HL -> 1HL | 18 | 1/18 | 0/18 | -7.82 to +0.39 |

- On MNIST and FashionMNIST the LS initialisation gives a small final-accuracy gain in most configurations, and the
  one-hidden-layer Student often ends up more accurate than its deeper Teacher.
- In the MNIST 3HL -> 2HL experiments, 10 of the 75 LS-initialised runs collapsed during training (final accuracy below
  half the Teacher's). This is what produces the large negative gaps in that row; the affected configurations are listed
  in `summary.csv` (`collapsed_runs`).
- On CIFAR-10 the LS initialisation is worse than random in almost every configuration.

**Provenance.** 795 of the 820 runs are matched, by seed, to the `mothership.py` log of the launch that produced them,
and each configuration's 5 runs come from a single launch. 15 runs (MNIST, ReLU, Set 1, 3HL -> 1HL `(2,5)`, `(4,3)`,
`(6,1)`) were produced by `old_Set_1.py`, whose settings are identical to Set 1. The remaining 10 runs (MNIST, ReLU,
Set 1, 2HL -> 1HL `(2,3)` and `(4,1)`, run on 18 June 2026) have no surviving log, so their settings cannot be confirmed
from the records. The `source` column of `summary.csv` gives this for every configuration.

### Dense, early runs (MNIST, ReLU)

Run before `mothership.py` existed: SGD, learning rate 0.01 for Teacher and Student, 20 epochs each, batch size 64,
Teacher widths [256, 128] (2HL) or [256, 128, 64] (3HL). These are separate runs from the ones above and are not
included in that table.

| Experiment | Produced by | Runs | Teacher | LS Student before training | LS Student final | Random final | Gap |
|---|---|---|---|---|---|---|---|
| 1HL -> 0HL | notebook (`1HL-->0HL/E*_.ipynb`) | 5 | 97.45 ± 0.03 | 88.96 ± 0.17 | 92.35 ± 0.10 | 92.34 ± 0.08 | +0.02 ± 0.09 |
| 2HL -> 0HL | notebook (`2HL-->0HL/E*_.ipynb`) | 5 | 97.65 ± 0.07 | 88.13 ± 0.28 | 92.33 ± 0.10 | 92.35 ± 0.07 | -0.02 ± 0.16 |
| 3HL -> 0HL | `old_Set_1.py` (`results.jsonl`) | 5 | 97.71 ± 0.07 | 87.09 ± 0.36 | 92.10 ± 0.11 | 92.36 ± 0.12 | -0.26 ± 0.21 |
| 2HL -> 1HL `(2,3)` | notebook (`(2,3)/E*_.ipynb`) | 6 | 97.67 ± 0.11 | 95.32 ± 0.15 | 98.02 ± 0.05 | 97.46 ± 0.08 | +0.56 ± 0.08 |
| 2HL -> 1HL `(3,2)` | notebook (`(3,2)/E*_.ipynb`) | 5 | 97.69 ± 0.07 | 93.55 ± 0.58 | 97.47 ± 0.28 | 97.37 ± 0.07 | +0.10 ± 0.31 |
| 2HL -> 1HL `(4,1)` | `old_Set_1.py` (`results.jsonl`) | 5 | 97.66 ± 0.12 | 91.42 ± 0.42 | 97.60 ± 0.08 | 97.32 ± 0.06 | +0.28 ± 0.08 |

For the linear (0HL) Students the LS initialisation gives a large head start (about 87-89% before any training), but
by the end of training the LS and randomly initialised Students are level.

### Convolutional (CIFAR-10, ReLU)

| Transform | Schedule (Teacher / fine-tune epochs) | Trials | Teacher | LS before training | Random before training | LS final | Random final | Gap |
|---|---|---|---|---|---|---|---|---|
| Exp 1: stack (D = 192) | 20 / 20 | 5 | 59.86 ± 0.68 | 31.52 ± 1.20 | 9.66 ± 1.24 | 36.39 ± 1.07 | 37.55 ± 1.38 | -1.16 ± 2.11 |
| Exp 2: pool (D = 48) | 20 / 20 | 5 | 59.86 ± 0.68 | 31.63 ± 1.49 | 9.71 ± 1.29 | 42.77 ± 0.76 | 42.89 ± 0.83 | -0.12 ± 0.57 |
| Exp 1: stack (D = 192) | 15 / 10 | 1 | 58.45 | 30.20 | 9.81 | 46.15 | 46.14 | +0.01 |
| Exp 2: pool (D = 48) | 15 / 10 | 1 | 58.45 | 30.18 | 10.51 | 46.53 | 46.29 | +0.24 |

Within each trial, both experiments share the same Teacher. The LS initialisation gives a head start of about 22 points
before training, which disappears during fine-tuning. With the 20 / 20 schedule, the pooled transform finishes about
6 points higher than the stacked one.

## Running

The `mothership.py` runs were done on CPU from the terminal; every run's seed is recorded in its `runs.csv`.
Before running, set `ROOT` at the top of `mothership.py` (and `CONV_ROOT` in `conv_ls_experiment.py`) to where you
want results written.

```bash
pip install -r requirements.txt
python src/dense/mothership.py            # runs the batch configured at the top of the file
python src/dense/mothership.py --report   # rebuilds reports from the runs.csv files
python src/conv/conv_ls_experiment.py --reps 5
```

Datasets are downloaded automatically by torchvision and are not stored in the repo.

## To do

- [ ] Decide whether to re-run conv trial 1 with the 20 / 20 schedule, so all six trials are comparable
- [ ] Investigate the collapsed MNIST 3HL -> 2HL runs
- [ ] Add result figures to this README
- [ ] Dataset disentanglement (per-class SVD initialisation): next direction

## Licence

MIT (see [`LICENSE`](LICENSE)).
