#!/usr/bin/env python3
"""Least-squares initialisation for a collapsed CNN (CIFAR-10).

Collapse a 3-conv teacher into a 1-conv student. The student's single conv is
initialised by least-squares to reproduce the teacher's PRE-ReLU h^(3) feature; it
then reuses the teacher's frozen classifier head W_1 and is fine-tuned.

We compare exactly two nets that are IDENTICAL in every respect except the conv
initialisation:
  * student  -> conv initialised by least-squares
  * random   -> conv initialised randomly
Both use the same transform T, the same 'same'-padded conv, the same frozen teacher
head W_1, and the same fine-tuning. The only variable is the LS init, so any accuracy
gap is attributable to it.

Transforms (fold 32x32 image into a 4x4 grid of channel vectors):
  * Exp 1  T  (stack / space-to-depth): pack all 64 px of each 8x8 block -> D=192
  * Exp 2  T' (pool):  mean-pool each 8x8 block to 4x4, then pack       -> D=48

Outputs, written INTO the existing tree (Exp 1 = stack, Exp 2 = pool):
  <ConvRoot>/Cifar10/ReLU/Exp <n>/
      runs.csv                 (appended, one row per run: teacher/student/random pre/post test acc)
      config_<timestamp>.txt   (per run: architectures + all settings)
      curves_<timestamp>.csv   (per-epoch test accuracy: teacher/student/random)
      curves_<timestamp>.png   (per-epoch test-accuracy graph)

ALL tunable settings live in the SETTINGS block below — one place per setting.
Command-line flags are only for per-run choices (which experiment, seed, device).

Usage:
    python conv_ls_experiment.py --sanity        # plumbing check only
    python conv_ls_experiment.py                 # one trial of both experiments, random seed
    python conv_ls_experiment.py --reps 5        # 5 independent trials of each experiment
    python conv_ls_experiment.py --exp stack     # only Exp 1
    python conv_ls_experiment.py --seed 123      # fix the base seed for reproducibility

Each repetition is an independent trial: a fresh teacher trained with its own seed,
appended as a new row to each experiment's runs.csv (with its own config/curves files).
"""
import argparse
import csv
import datetime
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T_tv
import matplotlib
matplotlib.use("Agg")          # headless: write PNG files, no display window
import matplotlib.pyplot as plt


# ============================================================================ #
#  SETTINGS  —  edit anything here. Each setting lives in exactly ONE place.    #
# ============================================================================ #

# --- where outputs and the dataset live -----------------------------------
CONV_ROOT = "/Users/kiro/Desktop/NN experiments/LS initialisation/Convolutional Layer Experiments"

# --- data / normalisation --------------------------------------------------
NORM_MEAN = (0.4914, 0.4822, 0.4465)   # per-channel CIFAR-10 mean
NORM_STD = (0.2470, 0.2435, 0.2616)    # per-channel CIFAR-10 std
BATCH_SIZE = 256
NUM_WORKERS = 2                        # DataLoader worker processes
# (No BatchNorm, no dropout, no data augmentation anywhere.)

# --- teacher architecture (3 conv layers) ----------------------------------
# conv geometry MUST keep conv3's output at FEATURE_CH x 4 x 4 so the 4x4-grid
# transforms T and the frozen 512-wide head W_1 still line up. k=3,s=2,p=1 halves
# the spatial size each layer (32 -> 16 -> 8 -> 4); an invariant check enforces it.
TEACHER_CHANNELS = (8, 16, 32)         # (conv1, conv2, conv3) output channels
TEACHER_KERNEL = 3
TEACHER_STRIDE = 2
TEACHER_PADDING = 1

# --- student conv ----------------------------------------------------------
STUDENT_KERNEL = 2                     # 'same' padding is derived (asymmetric if even)

# --- least-squares init ----------------------------------------------------
N_LS = 50000                           # images used to build the LS system
LAMBDA = 1e-3                          # ridge scale on mean(diag(P P^T))

# --- optimisation (shared by teacher, student, random) ---------------------
OPTIMIZER = "sgd"                      # "sgd" or "adam"
LR = 0.05                              # SGD wants a higher LR than Adam (~1e-3); tune here
MOMENTUM = 0.9                         # SGD momentum (ignored when OPTIMIZER="adam")
EPOCHS_TEACHER = 20                    # teacher training epochs
EPOCHS_FT = 20                         # student & random fine-tune epochs (head frozen)

# ============================================================================ #
#  End of SETTINGS. Everything below is derived from / uses the values above.   #
# ============================================================================ #

DATA_DIR = os.path.join(CONV_ROOT, "datasets")
EXP_DIR = {  # Exp 1 = stack, Exp 2 = pool
    "stack": os.path.join(CONV_ROOT, "Cifar10", "ReLU", "Exp 1"),
    "pool":  os.path.join(CONV_ROOT, "Cifar10", "ReLU", "Exp 2"),
}
GRID = 4                                       # T folds each image to GRID x GRID cells
FEATURE_CH = TEACHER_CHANNELS[-1]              # h^(3) channels = student conv out-channels
FLAT_DIM = FEATURE_CH * GRID * GRID            # classifier input width (= 512 by default)


def same_pad(k):
    """(left,right,top,bottom) 'same' padding for a stride-1 conv, kernel k.

    Odd k is symmetric; even k is asymmetric (e.g. k=2 -> (0,1,0,1)). Applied
    identically in the LS unfold and the student conv so the flatten order matches.
    """
    lo = (k - 1) // 2
    hi = (k - 1) - lo
    return (lo, hi, lo, hi)


STUDENT_PAD = same_pad(STUDENT_KERNEL)


def make_optimizer(params):
    """Build the optimiser named in SETTINGS (shared by all three models)."""
    if OPTIMIZER.lower() == "sgd":
        return torch.optim.SGD(params, lr=LR, momentum=MOMENTUM)
    if OPTIMIZER.lower() == "adam":
        return torch.optim.Adam(params, lr=LR)
    raise ValueError(f"unknown OPTIMIZER {OPTIMIZER!r} (use 'sgd' or 'adam')")


# --------------------------------------------------------------------------- #
# Teacher: 3-conv net; conv3's PRE-ReLU output is the LS target h^(3).         #
#   3x32x32 -> ... -> FEATURE_CH x 4 x 4 -> flatten -> W_1 -> 10               #
# --------------------------------------------------------------------------- #
class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        c1, c2, c3 = TEACHER_CHANNELS
        k, s, p = TEACHER_KERNEL, TEACHER_STRIDE, TEACHER_PADDING
        self.conv1 = nn.Conv2d(3, c1, kernel_size=k, stride=s, padding=p)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=k, stride=s, padding=p)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=k, stride=s, padding=p)
        self.W_1 = nn.Linear(FLAT_DIM, 10)   # trained head, reused frozen by the students

    def forward(self, x, return_h3=False):
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h3_pre = self.conv3(h)               # PRE-ReLU h^(3), the LS target
        logits = self.W_1(F.relu(h3_pre).flatten(1))
        if return_h3:
            return logits, h3_pre
        return logits


# --------------------------------------------------------------------------- #
# Transforms T (both fold space -> channels on a 4x4 grid).                    #
# --------------------------------------------------------------------------- #
def T_stack(x):
    """Exp 1: lossless space-to-depth, 8x8 blocks -> D=192, output (N,192,4,4)."""
    return F.pixel_unshuffle(x, downscale_factor=8)


def T_pool(x):
    """Exp 2: mean-pool each 8x8 block to 4x4, then pack -> D=48, output (N,48,4,4)."""
    x = F.avg_pool2d(x, kernel_size=2, stride=2)          # (N,3,16,16)
    return F.pixel_unshuffle(x, downscale_factor=4)        # (N,48,4,4)


# name -> (fn, D, pooling description)
TRANSFORMS = {
    "stack": (T_stack, 192, "none"),
    "pool":  (T_pool, 48, "avg_pool2d k=2,s=2 before packing"),
}


def pad_same(feat):
    """Apply the derived 'same' padding for the student kernel to a feature map."""
    return F.pad(feat, STUDENT_PAD)


# --------------------------------------------------------------------------- #
# Student / random net: single conv (D->FEATURE_CH,'same') -> ReLU -> W_1.     #
# Identical for both; they differ only in how self.conv is initialised.        #
# --------------------------------------------------------------------------- #
class ConvStudent(nn.Module):
    def __init__(self, transform, D, W_1_weight, W_1_bias):
        super().__init__()
        self.transform = transform
        self.conv = nn.Conv2d(D, FEATURE_CH, kernel_size=STUDENT_KERNEL, stride=1, padding=0)
        self.W_1 = nn.Linear(FLAT_DIM, 10)
        with torch.no_grad():                 # reuse teacher's head, then freeze it
            self.W_1.weight.copy_(W_1_weight)
            self.W_1.bias.copy_(W_1_bias)
        for p in self.W_1.parameters():
            p.requires_grad_(False)

    def features_pre(self, x):
        return self.conv(pad_same(self.transform(x)))     # pre-ReLU (N,FEATURE_CH,4,4)

    def forward(self, x):
        return self.W_1(F.relu(self.features_pre(x)).flatten(1))


# --------------------------------------------------------------------------- #
# LS initialisation: ridge LS in the im2col domain, reshape to a conv kernel.  #
#   W_mat = Y P^T (P P^T + lam I)^-1,   W_st = reshape(W_mat,(C,D,k,k))         #
# --------------------------------------------------------------------------- #
def build_patches(feat):
    """im2col of a transformed feature. Returns P of shape (D*k*k, GRID*GRID*N).

    F.unfold orders the patch dim as (channel, kh, kw); reshaping the LS weight with
    .view(C, D, k, k) uses the same order, so the flatten order lines up automatically.
    """
    cols = F.unfold(pad_same(feat), kernel_size=STUDENT_KERNEL)   # (N, D*k*k, L)
    N, patch, L = cols.shape
    return cols.permute(1, 0, 2).reshape(patch, N * L)            # (D*k*k, L*N)


def accumulate_moments(batches, D):
    """Sum the LS normal-equation moments over minibatches, never holding full P.

    batches: iterable of (feats:(b,D,4,4), targets:(b,C,4,4)).
    Returns PPt:(D*k*k, D*k*k), YPt:(C, D*k*k), yy=sum||Y||^2 (scalar), n=#images.
    """
    Dk2 = D * STUDENT_KERNEL * STUDENT_KERNEL
    PPt = YPt = None
    yy = 0.0
    n = 0
    for feats, targets in batches:
        P = build_patches(feats)                              # (D*k*k, L*b)
        Y = targets.permute(1, 0, 2, 3).reshape(FEATURE_CH, -1)   # (C, L*b)
        if PPt is None:
            PPt = torch.zeros(Dk2, Dk2, device=P.device, dtype=P.dtype)
            YPt = torch.zeros(FEATURE_CH, Dk2, device=P.device, dtype=P.dtype)
        PPt += P @ P.t()                                      # (D*k*k, D*k*k)
        YPt += Y @ P.t()                                      # (C, D*k*k)
        yy += (Y * Y).sum().item()
        n += targets.shape[0]
    return PPt, YPt, yy, n


def ls_fit(batches, D, lam_scale=LAMBDA):
    """Ridge LS from streamed batches. Identical solution to forming the full P.

    W_mat = YPt (PPt + lam I)^-1,   W_st = reshape(W_mat, (C, D, k, k)).
    Residual (1/N) sum||W*T(x)-h||^2 = (1/N)[ tr(W PPt W^T) - 2 tr(W YPt^T) + ||Y||^2 ],
    computed from the moments so the patch matrix is never materialised.
    """
    PPt, YPt, yy, n = accumulate_moments(batches, D)
    lam = lam_scale * PPt.diag().mean()
    A = PPt + lam * torch.eye(PPt.shape[0], device=PPt.device, dtype=PPt.dtype)
    W_mat = torch.linalg.solve(A, YPt.t()).t()               # (C, D*k*k)

    # Residual (1/N) sum||W*T(x)-h||^2 from moments (never re-touches the data).
    # Accurate whenever the residual isn't negligibly small vs ||Y||^2 (i.e. the real,
    # non-linear teacher); the linear sanity case checks W directly instead.
    resid_total = (W_mat @ PPt * W_mat).sum() - 2.0 * (W_mat * YPt).sum() + yy
    residual = resid_total.item() / n
    W_st = W_mat.reshape(FEATURE_CH, D, STUDENT_KERNEL, STUDENT_KERNEL).contiguous()
    return W_st, residual, n


# --------------------------------------------------------------------------- #
# Sanity check: on a LINEAR target LS must recover W_true exactly.             #
# --------------------------------------------------------------------------- #
def sanity_check(device):
    print("=== Sanity check (linear target, LS must be exact) ===")
    x = torch.randn(256, 3, 32, 32, device=device)
    for name, (transform, D, _) in TRANSFORMS.items():
        feats = transform(x)
        W_true = torch.randn(FEATURE_CH, D, STUDENT_KERNEL, STUDENT_KERNEL, device=device)
        Y = F.conv2d(pad_same(feats), W_true)              # linear target, no ReLU
        W_st, _, _ = ls_fit([(feats, Y)], D, lam_scale=1e-8)
        werr = (W_st - W_true).abs().max().item()
        # True residual by reconstruction (data is tiny here) — the moment formula's
        # float32 cancellation is meaningless when the true residual is ~0.
        resid = ((F.conv2d(pad_same(feats), W_st) - Y) ** 2).sum().item() / x.shape[0]
        print(f"  T={name:5s} k={STUDENT_KERNEL}: max|W_st-W_true|={werr:.2e}  residual={resid:.2e}")
        assert werr < 1e-3, "flatten-order / padding bug: weights not recovered"
    print("  OK: plumbing verified.\n")


# --------------------------------------------------------------------------- #
# Data / eval / training helpers.                                             #
# --------------------------------------------------------------------------- #
def get_loaders():
    tf = T_tv.Compose([T_tv.ToTensor(), T_tv.Normalize(NORM_MEAN, NORM_STD)])
    train = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=tf)
    test = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=tf)
    return (DataLoader(train, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS),
            DataLoader(test, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS))


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def train_model(model, train_loader, test_loader, device, epochs, tag):
    """Train trainable params; print & record test accuracy each epoch.

    Returns (pre, post, curve) where curve = [epoch0 (pre), epoch1, ..., epochN].
    """
    curve = [accuracy(model, test_loader, device)]
    print(f"  [{tag}] epoch 00 (pre)  test {curve[0]:.2f}%")
    opt = make_optimizer([p for p in model.parameters() if p.requires_grad])
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        acc = accuracy(model, test_loader, device)
        curve.append(acc)
        print(f"  [{tag}] epoch {ep:02d}      test {acc:.2f}%")
    return curve[0], curve[-1], curve


@torch.no_grad()
def ls_batches(teacher, transform, loader, device, n_max):
    """Stream (transformed inputs, PRE-ReLU h^(3)) batches for the LS system.

    Yields one batch at a time (up to n_max images total) so the LS moments can be
    accumulated without ever holding all images or the full patch matrix in memory.
    """
    teacher.eval()
    n = 0
    for x, _ in loader:
        if n >= n_max:
            break
        x = x.to(device)
        take = min(x.shape[0], n_max - n)
        x = x[:take]
        _, h3 = teacher(x, return_h3=True)
        yield transform(x), h3
        n += take


# --------------------------------------------------------------------------- #
# Output writers.                                                             #
# --------------------------------------------------------------------------- #
CSV_HEADER = ["timestamp", "seed", "transform", "D",
              "teacher_pre", "teacher_post",
              "student_pre", "student_post",
              "random_pre", "random_post"]


def append_run(exp_dir, row):
    os.makedirs(exp_dir, exist_ok=True)
    path = os.path.join(exp_dir, "runs.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(CSV_HEADER)
        w.writerow([row[k] for k in CSV_HEADER])
    return path


def save_curves(exp_dir, stamp, name, D, teacher_curve, student_curve, random_curve):
    """Write per-epoch test-accuracy curves as CSV + PNG (teacher/student/random)."""
    def cell(c, i):
        return f"{c[i]:.2f}" if i < len(c) else ""
    n = max(len(teacher_curve), len(student_curve), len(random_curve))
    csv_path = os.path.join(exp_dir, f"curves_{stamp}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "teacher_test_acc", "student_test_acc", "random_test_acc"])
        for i in range(n):
            w.writerow([i, cell(teacher_curve, i), cell(student_curve, i), cell(random_curve, i)])

    png_path = os.path.join(exp_dir, f"curves_{stamp}.png")
    plt.figure(figsize=(7, 4.5))
    plt.plot(range(len(teacher_curve)), teacher_curve, "o-", color="tab:green", label="teacher")
    plt.plot(range(len(student_curve)), student_curve, "s-", color="tab:blue", label="student (LS init)")
    plt.plot(range(len(random_curve)), random_curve, "^-", color="tab:orange", label="random init")
    plt.xlabel("epoch  (0 = pre-training)")
    plt.ylabel("test accuracy (%)")
    plt.title(f"Exp {'1' if name == 'stack' else '2'}: T={name} (D={D}) — test accuracy per epoch")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(png_path, dpi=130); plt.close()
    return csv_path, png_path


def write_config(exp_dir, stamp, info):
    c1, c2, c3 = TEACHER_CHANNELS
    tk, ts, tp = TEACHER_KERNEL, TEACHER_STRIDE, TEACHER_PADDING
    opt_desc = f"SGD (momentum={MOMENTUM})" if OPTIMIZER.lower() == "sgd" else "Adam"
    path = os.path.join(exp_dir, f"config_{stamp}.txt")
    lines = [
        f"Run timestamp : {info['timestamp']}",
        f"Seed          : {info['seed']}",
        f"Device        : {info['device']}",
        "",
        "== Data ==",
        f"  dataset     : CIFAR-10  (no augmentation, no BatchNorm/dropout)",
        f"  normalise   : mean={NORM_MEAN}  std={NORM_STD}",
        f"  batch size  : {BATCH_SIZE}",
        "",
        "== Transform T ==",
        f"  name        : {info['transform']}  ({'Exp 1' if info['transform']=='stack' else 'Exp 2'})",
        f"  D (channels): {info['D']}",
        f"  pooling     : {info['pooling']}",
        "",
        "== Teacher (3-conv) ==",
        f"  conv1: Conv2d(3,{c1}, k={tk}, stride={ts}, pad={tp}) -> ReLU",
        f"  conv2: Conv2d({c1},{c2}, k={tk}, stride={ts}, pad={tp}) -> ReLU",
        f"  conv3: Conv2d({c2},{c3}, k={tk}, stride={ts}, pad={tp})   "
        f"(PRE-ReLU = LS target h^(3), {c3}x{GRID}x{GRID})",
        f"  head : Linear({FLAT_DIM},10)   (= W_1, reused frozen by students)",
        "",
        "== Student / random net (identical except conv init) ==",
        f"  transform T -> ({info['D']}x{GRID}x{GRID})",
        f"  conv : Conv2d({info['D']},{FEATURE_CH}, k={STUDENT_KERNEL}, stride=1, "
        f"pad={STUDENT_PAD} 'same') -> ReLU",
        f"  head : Linear({FLAT_DIM},10)   (= teacher's W_1, FROZEN)",
        f"  student conv init : least-squares (ridge lambda_scale={LAMBDA})",
        "  random  conv init : PyTorch default (Kaiming uniform)",
        f"  LS residual (1/N)sum||W*T(x)-h^(3)||^2 : {info['ls_residual']:.6f}  (N={info['n_ls']})",
        "",
        "== Optimisation (shared by teacher, student, random) ==",
        f"  optimiser        : {opt_desc}",
        f"  learning rate    : {LR}",
        f"  teacher epochs   : {EPOCHS_TEACHER}",
        f"  fine-tune epochs : {EPOCHS_FT}  (student & random; head frozen)",
        "",
        "== Test accuracy (%) ==",
        f"  teacher : pre {info['teacher_pre']:.2f}  post {info['teacher_post']:.2f}",
        f"  student : pre {info['student_pre']:.2f}  post {info['student_post']:.2f}",
        f"  random  : pre {info['random_pre']:.2f}  post {info['random_post']:.2f}",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- #
# One experiment (one transform) using an already-trained teacher.            #
# --------------------------------------------------------------------------- #
def run_experiment(name, teacher, teacher_pre, teacher_post, teacher_curve,
                   train_loader, test_loader, device, seed, stamp):
    transform, D, pooling = TRANSFORMS[name]
    exp_dir = EXP_DIR[name]
    W1_w, W1_b = teacher.W_1.weight.detach(), teacher.W_1.bias.detach()
    print(f"\n========== Exp {'1' if name=='stack' else '2'}: T={name} (D={D}) ==========")

    # LS system, accumulated batch-by-batch (memory flat regardless of N_LS).
    W_st, residual, n_ls = ls_fit(
        ls_batches(teacher, transform, train_loader, device, N_LS), D, lam_scale=LAMBDA)
    print(f"LS residual (1/N)sum||W*T(x)-h^(3)||^2 = {residual:.4f}  (N={n_ls})\n")

    # Student: conv <- LS, head frozen.
    student = ConvStudent(transform, D, W1_w, W1_b).to(device)
    with torch.no_grad():
        student.conv.weight.copy_(W_st)
        student.conv.bias.zero_()
    s_pre, s_post, s_curve = train_model(student, train_loader, test_loader, device,
                                         EPOCHS_FT, "student")

    # Random: identical net, conv left at default random init.
    rnd = ConvStudent(transform, D, W1_w, W1_b).to(device)
    r_pre, r_post, r_curve = train_model(rnd, train_loader, test_loader, device,
                                         EPOCHS_FT, "random ")

    row = {"timestamp": stamp, "seed": seed, "transform": name, "D": D,
           "teacher_pre": round(teacher_pre, 2), "teacher_post": round(teacher_post, 2),
           "student_pre": round(s_pre, 2), "student_post": round(s_post, 2),
           "random_pre": round(r_pre, 2), "random_post": round(r_post, 2)}
    csv_path = append_run(exp_dir, row)
    cfg_path = write_config(exp_dir, stamp, {
        **row, "device": str(device), "pooling": pooling,
        "ls_residual": residual, "n_ls": n_ls})
    curve_csv, curve_png = save_curves(exp_dir, stamp, name, D,
                                       teacher_curve, s_curve, r_curve)
    print(f"\nWrote: {csv_path}\n       {cfg_path}\n       {curve_csv}\n       {curve_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sanity", action="store_true", help="run only the plumbing check")
    ap.add_argument("--exp", choices=["stack", "pool", "both"], default="both")
    ap.add_argument("--reps", type=int, default=1,
                    help="independent trials per experiment (fresh teacher + seed each)")
    ap.add_argument("--seed", type=int, default=None,
                    help="base seed; rep r uses base+r. default: random per rep")
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}   optimiser: {OPTIMIZER} (lr={LR})   "
          f"reps: {args.reps}   exp: {args.exp}\n")

    if args.sanity:
        sanity_check(device)
        return
    sanity_check(device)   # always verify plumbing before the real run

    train_loader, test_loader = get_loaders()
    exps = ["stack", "pool"] if args.exp == "both" else [args.exp]

    for rep in range(args.reps):
        # Independent trial: its own seed (deterministic offset if --seed given).
        seed = (args.seed + rep) if args.seed is not None else random.randint(0, 2**31 - 1)
        torch.manual_seed(seed)
        random.seed(seed)
        print(f"\n############ Trial {rep + 1}/{args.reps}   seed {seed} ############")

        # Fresh teacher per trial (matches the dense-layer runs.csv convention).
        print(f"Training teacher ({EPOCHS_TEACHER} epochs) ...")
        teacher = Teacher().to(device)
        # Invariant: conv3 must yield FEATURE_CH x GRID x GRID or T / W_1 won't line up.
        with torch.no_grad():
            _, h3 = teacher(torch.zeros(1, 3, 32, 32, device=device), return_h3=True)
        assert tuple(h3.shape[1:]) == (FEATURE_CH, GRID, GRID), (
            f"Teacher geometry gives h^(3) {tuple(h3.shape[1:])}, but the transforms T and "
            f"student interface require ({FEATURE_CH},{GRID},{GRID}). Adjust the TEACHER_* settings.")

        t_pre, t_post, t_curve = train_model(teacher, train_loader, test_loader, device,
                                             EPOCHS_TEACHER, "teacher")
        print(f"Teacher test accuracy: pre {t_pre:.2f}%  post {t_post:.2f}%")

        # Unique per-trial stamp (seconds + seed) so config/curves files never collide.
        stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + f"_s{seed}"
        for name in exps:
            run_experiment(name, teacher, t_pre, t_post, t_curve,
                           train_loader, test_loader, device, seed, stamp)

    print(f"\nDone: {args.reps} trial(s) x {len(exps)} experiment(s).")


if __name__ == "__main__":
    main()
