# Least-Squares Initialisation for Neural Network Compression

**Orion Stylianou** (University of Bristol), supervised by **Dr Yannis Pantazis**
(Institute of Applied and Computational Mathematics, FORTH). Summer 2026.

> Status: work in progress (see [To do](#to-do)). The code in `src/` is exactly the code that produced the results in `results/`.

## The idea

Train a deep *teacher* network as usual. Then build a shallower *student*, and instead of initialising
it randomly, fit each of its weight matrices by **least squares** to reproduce a block of consecutive
operations in the teacher. Finally fine-tune the student, and compare it with an identical student
that started from a random initialisation.

**Dense networks.** An N-hidden-layer teacher is a sequence of 2N+1 operations
(W1, σ, W2, σ, …, W_{N+1}). A student with M hidden layers has M+1 weight matrices. A tuple
(n1, …, n_{M+1}) with Σ nk = 2N+1 says how many consecutive teacher operations each student matrix is
fitted to. For example, `(2,3)` collapses a 2-hidden-layer teacher into a 1-hidden-layer student:
the student's first matrix imitates W1 followed by σ, and its second imitates W2, σ, W3. Fits are done greedily, layer by
layer, on the training set (bias absorbed by a column of ones). Full derivation:
[`docs/dense_ls_method.pdf`](docs/dense_ls_method.pdf).

**Convolutional layers.** Three stride-2 convolutions are collapsed into one convolution. A fixed,
parameter-free reshuffle (`pixel_unshuffle`, optionally after average pooling) first moves spatial
information into channels. The convolution is then rewritten as a matrix product (im2col), and solved
as a ridge regression from accumulated moments PPᵀ and YPᵀ, so the patch matrix (~2.5 GB) is never built.
Full write-up: [`docs/conv_ls_method.pdf`](docs/conv_ls_method.pdf).

## Main results so far

**Dense:** 164 configurations × 5 seeds = 820 runs, over MNIST, FashionMNIST and CIFAR-10, with ReLU, GELU and SiLU.
Teacher widths [256, 128, 64]. Full table: [`results/dense/summary.csv`](results/dense/summary.csv).

| Dataset | Configs | LS student beats random student | LS student beats its teacher | Best mean gain (pp) |
|---|---|---|---|---|
| MNIST | 74 | 76% (86% for 1HL students) | 53% | +0.66 |
| FashionMNIST | 60 | 100% | 90% | +1.52 |
| CIFAR-10 | 30 | 3% | 0% | +0.39 |

- On MNIST and FashionMNIST the LS initialisation gives a small but consistent final-accuracy gain, and
  the compressed one-hidden-layer student often ends up *better* than the deeper teacher.
- Tuples that give the student's first layer only a short block of the teacher (e.g. `(1,4)`, `(2,3)`, `(1,6)`, `(2,5)`)
  work best; giving the last layer a short block (e.g. `(5,2)`, `(6,1)`) works worst.
- Some 3HL→2HL students on MNIST collapse during fine-tuning (visible as very large standard deviations in `summary.csv`, e.g. `(4,2,1)`).
- On CIFAR-10 the advantage disappears and mostly reverses. Note that the "diverged" flag (final accuracy < 50%)
  fires on every CIFAR-10 run simply because the teacher itself only reaches ~50%, so it is not meaningful there.

**Early experiments (MNIST, ReLU, Set 1, run from notebooks before `mothership.py` existed):**
1HL→0HL, 2HL→0HL and 3HL→0HL students (a single linear layer), and the first 2HL→1HL runs for `(2,3)`, `(3,2)` and `(4,1)`.
For the 0HL students the LS initialisation gives a large head start (e.g. 3HL→0HL: 87.1% before any training) but finishes
level with random initialisation (92.10% vs 92.36%).

**Convolutional (CIFAR-10, ReLU, 6 seeds each; teacher 59.6%):**

| Transform | LS init | Random init | LS final | Random final | Gap |
|---|---|---|---|---|---|
| Exp 1: stack (D = 192, lossless) | 31.3 | 9.7 | 38.02 | 38.98 | −0.96 |
| Exp 2: pool + stack (D = 48, lossy) | 31.4 | 9.9 | 43.39 | 43.46 | −0.06 |

The LS head start (~+21.5 points before training) is large, but fine-tuning erases it.

## Repository layout

```
docs/                 method write-ups (dense proof, conv method) and the experiment key
src/dense/            mothership.py: runs any dense experiment from its tuple; report builders; CIFAR diagnostic
src/conv/             conv_ls_experiment.py: the convolutional experiments
src/notebooks/        Set_1_v1/v2.ipynb: the earlier notebook version of the dense pipeline
results/dense/        runs.csv per configuration: <dataset>/<activation>/Set_<k>/<N>HL--><M>HL/(tuple)/
results/dense/summary.csv   mean ± std of every configuration
                      (MNIST/ReLU/Set_1 also holds the early notebook experiments: E*_.ipynb with outputs,
                       results.jsonl and results_summary.txt)
results/conv/         runs.csv and learning curves for Exp 1 and Exp 2
```

Hyper-parameter "Sets" (all SGD, cross-entropy, no weight decay):

| Set | Teacher LR | Student LR | Teacher epochs | Student epochs | Momentum | Used for |
|---|---|---|---|---|---|---|
| 1 | 0.01 | 0.01 | 20 | 20 | 0 | MNIST, FashionMNIST |
| 2 | 0.002 | 0.01 | 100 | 20 | 0 | (not run yet) |
| 3 | 0.01 | 0.002 | 20 | 100 | 0 | MNIST, FashionMNIST |
| 4 | 0.01 | 0.01 | 100 | 100 | 0.9 | CIFAR-10 |

## Running

All experiments were run on CPU, single-threaded, from the terminal. Every run's seed is recorded in its `runs.csv`.
Before running, set `ROOT` at the top of `mothership.py` to where you want results written.

```bash
pip install -r requirements.txt
python src/dense/mothership.py            # runs the batch configured at the top of the file
python src/dense/mothership.py --report   # rebuilds reports from the runs.csv files
python src/conv/conv_ls_experiment.py
```

Datasets are downloaded automatically by torchvision and are not stored in the repo.

## To do

- [ ] Re-run the truncated conv seed and the diverged 3HL→2HL MNIST runs
- [ ] Add result figures to this README
- [ ] Dataset disentanglement (per-class SVD initialisation): next direction

## Licence

MIT (see [`LICENSE`](LICENSE)).
