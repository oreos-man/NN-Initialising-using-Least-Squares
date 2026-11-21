#!/usr/bin/env python3
"""
MOTHERSHIP — general dense-net least-squares-initialisation experiment runner.

One engine for ANY experiment under the Key.docx convention:
  - An N-hidden-layer teacher has 2N+1 operations (W1,ReLU,...,W_N,ReLU,W_{N+1}).
  - An M-hidden-layer student has M+1 weight matrices; the index tuple
    (n1,...,n_{M+1}), sum = 2N+1, says how many contiguous teacher operations each
    student matrix is least-squares-fit to approximate. This subsumes every
    "method" (i=(2,3), ii=(4,1), iii=(3), iv=(5), v=(2,5), vi=(4,3), vii=(6,1), ...).

A tuple alone fixes everything: N=(sum-1)/2, M=len-1, teacher widths = the chosen
Set's width schedule [:N], student widths are derived.

Outputs file into the EXISTING folder tree (never a parallel structure):
  ROOT/<dataset>/<activation>/Set_<k>/<N>HL-->`<M>`HL/(tuple)/
      runs.csv      (source of truth, appended one row per run)
      report.docx   (generated on demand: `python3 mothership.py --report`)
      report.pdf

Run a batch (plugged in, lid open):
  caffeinate -i nohup python3 mothership.py > mothership.log 2>&1 &
Regenerate all reports from the CSVs:
  python3 mothership.py --report
"""
import os, sys, re, csv, time, random, datetime, itertools, subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Thread cap: these are tiny MLPs, so intra-op threading just causes contention
# when several mothership processes run in parallel. PyTorch's own guidance is to
# use set_num_threads(1) for inter-op-heavy / multi-process workloads. Run N
# single-threaded processes (one per core) instead. Honour LS_NUM_THREADS to override.
torch.set_num_threads(int(os.environ.get('LS_NUM_THREADS', '1')))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass  # already initialised; ignore

# ============================================================================
# SETTINGS  — edit this block per batch, then run the file
# ============================================================================
ROOT = "/Users/kiro/Desktop/NN experiments/LS initialisation/Dense Layer Experiments"   # where dataset folders live
DATA_DIR = os.path.join(ROOT, 'datasets')                       # torchvision downloads cached here
KEY_DOC  = os.path.join(ROOT, 'Key.docx')                       # Set definitions are read from this Word table

# dataset name -> (torchvision class, mean, std, FOLDER name).  Add more here later.
DATASETS = {
    'mnist':         (datasets.MNIST,        (0.1307,),          (0.3081,),          'MNIST'),
    'fashion_mnist': (datasets.FashionMNIST, (0.2860,),          (0.3530,),          'FashionMNIST'),
    'cifar10':       (datasets.CIFAR10,      (0.49, 0.48, 0.45), (0.25, 0.24, 0.26), 'CIFAR10'),
}

# activation name -> (nn module, FOLDER name).  Add more here later.
ACTIVATIONS = {
    'relu': (nn.ReLU, 'ReLU_(A1)'),
    'gelu': (nn.GELU, 'GELU_(A2)'),
    'silu': (nn.SiLU, 'SiLU_(A3)'),
}

# Sets are READ FROM Key.docx (the table with a "Set Type" header). Add a new Set
# row in the doc and the next run picks it up automatically. If the doc can't be
# read, we fall back to these in-code defaults. Folder name = f'Set_{k}'.
DEFAULT_SETS = {
    1: dict(widths=[256, 128, 64], teacher_lr=0.01,  student_lr=0.01,  teacher_epochs=20,  student_epochs=20,  wd=0.0, loss='cross_entropy', opt='sgd', momentum=0.0),
    2: dict(widths=[256, 128, 64], teacher_lr=0.002, student_lr=0.01,  teacher_epochs=100, student_epochs=20,  wd=0.0, loss='cross_entropy', opt='sgd', momentum=0.0),
    3: dict(widths=[256, 128, 64], teacher_lr=0.01,  student_lr=0.002, teacher_epochs=20,  student_epochs=100, wd=0.0, loss='cross_entropy', opt='sgd', momentum=0.0),
}


def _parse_widths(s):
    s = s.strip().strip('[](){}').replace(' ', '')
    if not s:
        raise ValueError("empty teacher-widths cell")
    return [int(x) for x in s.split(',') if x != '']


def _norm_loss(s):
    s = s.strip().lower().replace(' ', '_').replace('-', '_')
    aliases = {'cross_entropy': 'cross_entropy', 'crossentropy': 'cross_entropy', 'ce': 'cross_entropy',
               'nll': 'nll', 'mse': 'mse', 'l1': 'l1'}
    if s not in aliases:
        raise ValueError(f"unrecognised loss {s!r}")
    return aliases[s]


def _norm_opt(s):
    s = s.strip().lower().replace(' ', '_')
    if s not in ('sgd', 'sgd_momentum', 'adam', 'adamw', 'rmsprop', 'adagrad'):
        raise ValueError(f"unrecognised optimiser {s!r}")
    return s


# Word column header (lower-cased, spaces removed) -> (Set field, parser)
_DOC_COLS = {
    'teacherwidths':       ('widths', _parse_widths),
    'teacherlearningrate': ('teacher_lr', float),
    'studentlearningrate': ('student_lr', float),
    'teacherepochs':       ('teacher_epochs', lambda x: int(float(x))),
    'studentepochs':       ('student_epochs', lambda x: int(float(x))),
    'weightdecay':         ('wd', float),
    'lossfunction':        ('loss', _norm_loss),
    'optimiser':           ('opt', _norm_opt),
    'optimizer':           ('opt', _norm_opt),
    'momentum':            ('momentum', float),
}
_REQUIRED = {'widths', 'teacher_lr', 'student_lr', 'teacher_epochs', 'student_epochs',
             'wd', 'loss', 'opt', 'momentum'}


def load_sets_from_doc(path=KEY_DOC):
    """Read the Set table from Key.docx into a SETS dict. Raises on a malformed doc."""
    from docx import Document
    doc = Document(path)
    table = None
    for t in doc.tables:
        head = [c.text.strip().lower().replace(' ', '') for c in t.rows[0].cells]
        if 'settype' in head:
            table = t; break
    if table is None:
        raise ValueError(f"no table with a 'Set Type' header found in {path}")
    headers = [c.text.strip().lower().replace(' ', '') for c in table.rows[0].cells]
    sets = {}
    for row in table.rows[1:]:
        cells = [c.text.strip() for c in row.cells]
        if not cells or not cells[0]:
            continue
        m = re.search(r'(\d+)', cells[0])          # "Set 1" -> 1
        if not m:
            continue
        k = int(m.group(1))
        entry = {}
        for hdr, val in zip(headers, cells):
            if hdr in _DOC_COLS:
                field, parser = _DOC_COLS[hdr]
                try:
                    entry[field] = parser(val)
                except Exception as e:
                    raise ValueError(f"Key.docx Set {k}, column '{hdr}': cannot parse {val!r} ({e})")
        missing = _REQUIRED - set(entry)
        if missing:
            raise ValueError(f"Key.docx Set {k} is missing column(s) {sorted(missing)}")
        sets[k] = entry
    if not sets:
        raise ValueError("Key.docx Set table has no data rows")
    return sets


try:
    SETS = load_sets_from_doc()
    SETS_SOURCE = f'Key.docx  (Sets: {sorted(SETS)})'
except Exception as _e:
    SETS = DEFAULT_SETS
    SETS_SOURCE = f'in-code DEFAULT_SETS  (could NOT read Key.docx: {_e})'


def all(N, M):
    """Helper: every valid index tuple for an N-HL teacher and M-HL student
    (all compositions of 2N+1 into M+1 positive parts)."""
    total, parts = 2 * N + 1, M + 1
    out = []
    for cuts in itertools.combinations(range(1, total), parts - 1):
        bounds = (0,) + cuts + (total,)
        out.append(tuple(bounds[i + 1] - bounds[i] for i in range(parts)))
    return out


# The groups to run, in order. Each entry is one (dataset, activation, set, reps)
# plus its index tuples. `experiments` is a list of tuples; splice in all(N=.., M=..)
# for a full sweep, e.g. experiments=[(2,3)] + all(N=2, M=1).
GROUPS = [
    # Launch D: g9, g10, g11, g12
    dict(dataset='fashion_mnist', activation='gelu', set=1, reps=5, experiments=all(N=2, M=1)+ all(N=3,M=1)),
    dict(dataset='fashion_mnist', activation='gelu', set=3, reps=5, experiments=all(N=2, M=1)+ all(N=3,M=1)),
    dict(dataset='fashion_mnist', activation='silu', set=1, reps=5, experiments=all(N=2, M=1)+ all(N=3,M=1)),
    dict(dataset='fashion_mnist', activation='silu', set=3, reps=5, experiments=all(N=2, M=1)+ all(N=3,M=1)),

    # Add more groups below — they run one after another in this single launch, e.g.:
    # dict(dataset='mnist',         activation='gelu', set=1, reps=5, experiments=all(N=2, M=1)),
    # dict(dataset='fashion_mnist', activation='silu', set=2, reps=3, experiments=[(2, 5), (6, 1)]),
]
# ============================================================================
# ENGINE  — you shouldn't need to edit below here
# ============================================================================


def pick_device():
    # CPU default: for these small MLPs the M2 GPU (MPS) is slower than CPU.
    # CUDA auto-used if present. Force with LS_DEVICE=cpu|mps|cuda.
    override = os.environ.get('LS_DEVICE')
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# ---- models ----------------------------------------------------------------
class MLP(nn.Module):
    """Generic dense net. hidden=[] gives a 0HL linear map."""
    def __init__(self, input_dim, hidden, num_classes, act):
        super().__init__()
        dims = [input_dim] + list(hidden) + [num_classes]
        self.linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.act = act()
        self.n_hidden = len(hidden)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        for i, lin in enumerate(self.linears):
            x = lin(x)
            if i < self.n_hidden:        # ReLU/act after every layer except the output
                x = self.act(x)
        return x

    def reps(self, x):
        """Return the ordered list of all 2N+1 representations r_1..r_{2N+1}:
        after each linear (pre-activation) and each activation (post-activation),
        ending in the logits."""
        x = x.view(x.size(0), -1)
        out = []
        for i, lin in enumerate(self.linears):
            x = lin(x); out.append(x)            # pre-activation z (or logits for last)
            if i < self.n_hidden:
                x = self.act(x); out.append(x)   # post-activation h
        return out


# ---- data / training helpers ----------------------------------------------
def get_data(name, batch_size):
    ds_cls, mean, std, _folder = DATASETS[name]
    os.makedirs(DATA_DIR, exist_ok=True)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_ds = ds_cls(DATA_DIR, train=True,  download=True, transform=tf)
    test_ds  = ds_cls(DATA_DIR, train=False, download=True, transform=tf)
    sample, _ = train_ds[0]
    input_dim = int(np.prod(sample.shape))
    num_classes = len(train_ds.classes)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=1000,       shuffle=False)
    ls_loader    = DataLoader(train_ds, batch_size=1000,       shuffle=False)
    return train_loader, test_loader, ls_loader, input_dim, num_classes


def make_loss(name, num_classes):
    if name == 'cross_entropy':
        return nn.CrossEntropyLoss(), False
    if name == 'nll':
        base = nn.NLLLoss(); return (lambda o, y: base(F.log_softmax(o, 1), y)), False
    if name == 'mse':
        base = nn.MSELoss();  return (lambda o, y: base(o, y)), True
    if name == 'l1':
        base = nn.L1Loss();   return (lambda o, y: base(o, y)), True
    raise ValueError(f"unknown loss {name!r}")


def make_optimizer(name, params, lr, wd, momentum):
    if name == 'sgd':     return optim.SGD(params, lr=lr, momentum=momentum, weight_decay=wd)
    if name == 'adam':    return optim.Adam(params, lr=lr, weight_decay=wd)
    if name == 'adamw':   return optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == 'rmsprop': return optim.RMSprop(params, lr=lr, weight_decay=wd)
    if name == 'adagrad': return optim.Adagrad(params, lr=lr, weight_decay=wd)
    raise ValueError(f"unknown optimizer {name!r}")


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def train(model, train_loader, test_loader, device, num_classes, hp, lr, epochs):
    model.to(device)
    loss_fn, one_hot = make_loss(hp['loss'], num_classes)
    opt = make_optimizer(hp['opt'], model.parameters(), lr, hp['wd'], hp['momentum'])
    history = []
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            target = F.one_hot(y, num_classes).float() if one_hot else y
            opt.zero_grad()
            loss_fn(model(x), target).backward()
            opt.step()
        history.append(evaluate(model, test_loader, device))
    return history


# ---- the experiment spec & least-squares construction ----------------------
def parse_tuple(tup, widths):
    """Validate an index tuple and derive (N, M, teacher_widths)."""
    if any((not isinstance(n, int)) or n < 1 for n in tup):
        raise ValueError(f"index {tup}: every entry must be a positive integer")
    s = sum(tup)
    if s % 2 == 0:
        raise ValueError(f"index {tup}: sum {s} must be odd (= 2N+1 for some teacher depth N)")
    N = (s - 1) // 2
    M = len(tup) - 1
    if N > len(widths):
        raise ValueError(f"index {tup} implies a {N}HL teacher but the Set's width "
                         f"schedule {widths} only has {len(widths)} widths")
    return N, M, list(widths[:N])


def ls_initialise(teacher, tup, ls_loader, input_dim, num_classes, act_cls, device):
    """Generic greedy layer-wise least-squares init from the index tuple.
    Returns (student_widths, [(W,b) per student layer])."""
    boundaries = list(itertools.accumulate(tup))      # c_k; last == 2N+1
    targets_needed = boundaries                        # 1-indexed rep positions

    # collect inputs and the needed teacher representations over the train set
    teacher.eval()
    X_list = []
    rep_lists = {c: [] for c in targets_needed}
    with torch.no_grad():
        for imgs, _ in ls_loader:
            imgs = imgs.to(device)
            X_list.append(imgs.view(imgs.size(0), -1).cpu())
            reps = teacher.reps(imgs)                  # r_1..r_{2N+1}
            for c in targets_needed:
                rep_lists[c].append(reps[c - 1].cpu())
    X = torch.cat(X_list).numpy()
    n = X.shape[0]
    ones = np.ones((n, 1), dtype=np.float32)
    S_tilde = np.hstack([X, ones])                     # S~_0 = [X | 1]

    act_fn = act_cls()
    student_widths, params = [], []
    for k, c in enumerate(boundaries):
        Tk = torch.cat(rep_lists[c]).numpy()           # (n, dim r_c)
        W, *_ = np.linalg.lstsq(S_tilde, Tk, rcond=None)   # (in+1, out)
        W = W.T                                        # (out, in+1)
        in_dim = S_tilde.shape[1] - 1
        params.append((torch.tensor(W[:, :in_dim], dtype=torch.float32),
                       torch.tensor(W[:, in_dim],  dtype=torch.float32)))
        if k < len(boundaries) - 1:                    # hidden layer -> apply activation, extend
            student_widths.append(Tk.shape[1])
            with torch.no_grad():
                H = act_fn(torch.tensor(S_tilde @ W.T, dtype=torch.float32)).numpy()
            S_tilde = np.hstack([H, ones])
    return student_widths, params


def run_experiment(tup, hp, data, device):
    train_loader, test_loader, ls_loader, INPUT_DIM, NUM_CLASSES = data
    N, M, teacher_widths = parse_tuple(tup, hp['widths'])
    act_cls = ACT_CLS

    teacher = MLP(INPUT_DIM, teacher_widths, NUM_CLASSES, act_cls).to(device)
    teacher_desc = arch_desc(INPUT_DIM, teacher_widths, NUM_CLASSES)
    hist_teacher = train(teacher, train_loader, test_loader, device, NUM_CLASSES,
                         hp, hp['teacher_lr'], hp['teacher_epochs'])
    acc_teacher = hist_teacher[-1]

    student_widths, params = ls_initialise(teacher, tup, ls_loader, INPUT_DIM,
                                           NUM_CLASSES, act_cls, device)
    student_desc = arch_desc(INPUT_DIM, student_widths, NUM_CLASSES)

    def make_student(init):
        m = MLP(INPUT_DIM, student_widths, NUM_CLASSES, act_cls)
        if init:
            with torch.no_grad():
                for lin, (W, b) in zip(m.linears, params):
                    lin.weight.copy_(W); lin.bias.copy_(b)
        return m.to(device)

    model_ls = make_student(init=True)
    student_pre = evaluate(model_ls, test_loader, device)
    student_final = train(model_ls, train_loader, test_loader, device, NUM_CLASSES,
                          hp, hp['student_lr'], hp['student_epochs'])[-1]

    model_rand = make_student(init=False)
    random_pre = evaluate(model_rand, test_loader, device)
    random_final = train(model_rand, train_loader, test_loader, device, NUM_CLASSES,
                         hp, hp['student_lr'], hp['student_epochs'])[-1]

    return dict(N=N, M=M, teacher_desc=teacher_desc, student_desc=student_desc,
                teacher_final=round(acc_teacher, 2),
                student_pre=round(student_pre, 2), random_pre=round(random_pre, 2),
                student_final=round(student_final, 2), random_final=round(random_final, 2),
                gap=round(student_final - random_final, 2))


# ---- naming / paths --------------------------------------------------------
def arch_desc(input_dim, hidden, num_classes):
    return '->'.join(str(d) for d in [input_dim] + list(hidden) + [num_classes])


def tuple_folder(tup):
    return '(' + ','.join(map(str, tup)) + ')'


def type_dir(dataset, activation, set_k, N, M, tup):
    if dataset not in DATASETS:   raise ValueError(f"unknown dataset {dataset!r} (add it to DATASETS)")
    if activation not in ACTIVATIONS: raise ValueError(f"unknown activation {activation!r} (add it to ACTIVATIONS)")
    if set_k not in SETS:         raise ValueError(f"unknown Set {set_k!r} (add it to SETS)")
    return os.path.join(ROOT, DATASETS[dataset][3], ACTIVATIONS[activation][1],
                        f'Set_{set_k}', f'{N}HL-->{M}HL', tuple_folder(tup))


RUN_COLS = ['timestamp', 'seed', 'teacher_final', 'student_pre', 'random_pre',
            'student_final', 'random_final', 'gap']


# ---- batch driver ----------------------------------------------------------
_DATA_CACHE = {}


def _load_data(dataset):
    if dataset not in _DATA_CACHE:
        print(f'Loading dataset {dataset!r} (downloads to {DATA_DIR} on first use)...', flush=True)
        _DATA_CACHE[dataset] = get_data(dataset, 64)
        d = _DATA_CACHE[dataset]
        print(f'  ready: input_dim={d[3]} classes={d[4]}', flush=True)
    return _DATA_CACHE[dataset]


def run_all():
    """Run every group in GROUPS, in order, in this single launch."""
    global ACT_CLS
    device = pick_device()
    print(f'=== MOTHERSHIP: {len(GROUPS)} group(s) | device={device} ===', flush=True)
    print(f'Sets loaded from {SETS_SOURCE}\n', flush=True)

    # Validate every group up front so a typo aborts before any training starts.
    plans = []
    for gi, g in enumerate(GROUPS, 1):
        if g['dataset'] not in DATASETS:       raise ValueError(f"group {gi}: unknown dataset {g['dataset']!r}")
        if g['activation'] not in ACTIVATIONS: raise ValueError(f"group {gi}: unknown activation {g['activation']!r}")
        if g['set'] not in SETS:               raise ValueError(f"group {gi}: unknown Set {g['set']!r}")
        hp = SETS[g['set']]
        parsed = [(tup,) + tuple(parse_tuple(tup, hp['widths'])) for tup in g['experiments']]
        plans.append((g, hp, parsed))
    total = sum(len(parsed) * g['reps'] for g, hp, parsed in plans)

    done, t0 = 0, time.time()
    for gi, (g, hp, parsed) in enumerate(plans, 1):
        dataset, activation, set_k, reps = g['dataset'], g['activation'], g['set'], g['reps']
        ACT_CLS = ACTIVATIONS[activation][0]
        print(f'--- group {gi}/{len(plans)}: dataset={dataset} act={activation} Set={set_k} '
              f'| {len(parsed)} experiment(s) x {reps} reps ---', flush=True)
        data = _load_data(dataset)
        for tup, N, M, twidths in parsed:
            dest = type_dir(dataset, activation, set_k, N, M, tup)
            os.makedirs(dest, exist_ok=True)
            csv_path = os.path.join(dest, 'runs.csv')
            for r in range(1, reps + 1):
                done += 1
                seed = random.SystemRandom().randint(0, 2**31 - 1)
                torch.manual_seed(seed); np.random.seed(seed)
                if device.type == 'cuda':
                    torch.cuda.manual_seed_all(seed)
                print(f'[{done}/{total}] g{gi} {tuple_folder(tup)} ({N}HL-->{M}HL) rep {r}/{reps} '
                      f'seed={seed} ...', flush=True)
                try:
                    res = run_experiment(tup, hp, data, device)
                except Exception as e:
                    print(f'    !! run failed: {e!r}', flush=True)
                    continue
                row = {'timestamp': datetime.datetime.now().isoformat(timespec='seconds'), 'seed': seed,
                       'teacher_final': res['teacher_final'], 'student_pre': res['student_pre'],
                       'random_pre': res['random_pre'], 'student_final': res['student_final'],
                       'random_final': res['random_final'], 'gap': res['gap']}
                write_header = not os.path.exists(csv_path)
                with open(csv_path, 'a', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=RUN_COLS)
                    if write_header:
                        w.writeheader()
                    w.writerow(row); f.flush()
                eta = (time.time() - t0) / done * (total - done)
                print(f"    teacher={res['teacher_final']:.2f}  student_pre={res['student_pre']:.2f}  "
                      f"student_final={res['student_final']:.2f}  random_final={res['random_final']:.2f}  "
                      f"gap={res['gap']:+.2f}  (ETA {eta/60:.1f} min)", flush=True)

    print(f'\nDONE all groups in {(time.time()-t0)/60:.1f} min. '
          f'Build reports any time with:  python3 mothership.py --report', flush=True)


# ---- report generation -----------------------------------------------------
def _mean_std(vals):
    a = np.array(vals, dtype=float)
    return a.mean(), (a.std() if len(a) > 1 else 0.0)


def report_markdown(dest):
    """Build the Markdown report for one type folder from its runs.csv."""
    csv_path = os.path.join(dest, 'runs.csv')
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    # recover the spec from the folder path: .../<dataset>/<activation>/Set_k/NHL-->MHL/(tuple)
    parts = dest.rstrip('/').split(os.sep)
    dataset_folder, activation_folder, set_folder, transition, tup_folder = parts[-5:]
    set_k = int(set_folder.split('_')[1]); hp = SETS[set_k]
    tup = tuple(int(x) for x in tup_folder.strip('()').split(','))
    N, M, twidths = parse_tuple(tup, hp['widths'])
    # derive student widths from a dummy build (cheap; no training)
    in_dim = {'MNIST': 784, 'FashionMNIST': 784, 'CIFAR10': 3072}.get(dataset_folder, 784)
    swidths = student_widths_from_tuple(tup, twidths)

    cols = ['teacher_final', 'student_pre', 'random_pre', 'student_final', 'random_final', 'gap']
    md = []
    md.append(f"# {transition} {tup_folder} — {dataset_folder} / {activation_folder} / {set_folder}\n")
    md.append(f"**Teacher** ({N}HL): `{arch_desc(in_dim, twidths, 10)}`  ")
    md.append(f"**Student** ({M}HL): `{arch_desc(in_dim, swidths, 10)}`  ")
    md.append(f"**Random baseline**: same architecture as the student.\n")
    md.append("**Set %d hyperparameters:** teacher LR %s (%d ep), student LR %s (%d ep); "
              "weight decay %s, loss %s, optimiser %s, momentum %s.\n"
              % (set_k, hp['teacher_lr'], hp['teacher_epochs'], hp['student_lr'],
                 hp['student_epochs'], hp['wd'], hp['loss'], hp['opt'], hp['momentum']))
    header = ['Run', 'Teacher final', 'Student pre', 'Random pre', 'Student final', 'Random final', 'Gap']
    md.append('| ' + ' | '.join(header) + ' |')
    md.append('|' + '---|' * len(header))
    for i, row in enumerate(rows, 1):
        md.append('| ' + ' | '.join([str(i)] + [row[c] for c in cols]) + ' |')
    means = []
    for c in cols:
        m, s = _mean_std([float(r[c]) for r in rows])
        means.append(f'{m:.2f} ± {s:.2f}')
    md.append('| **Mean ± SD** | ' + ' | '.join(f'**{x}**' for x in means) + ' |')
    md.append(f"\n*{len(rows)} run(s). Regenerated {datetime.datetime.now().isoformat(timespec='seconds')}.*")
    return '\n'.join(md)


def student_widths_from_tuple(tup, teacher_widths):
    """Derive student hidden widths from the tuple without training: a hidden
    student matrix's output dim = dim of the teacher rep at its boundary."""
    boundaries = list(itertools.accumulate(tup))[:-1]   # exclude the logits boundary
    # rep dims in order: z1=w1,h1=w1,z2=w2,h2=w2,...; index c -> teacher layer ceil(c/2) width
    widths = []
    for c in boundaries:
        layer = (c + 1) // 2          # 1-indexed teacher hidden layer
        widths.append(teacher_widths[layer - 1])
    return widths


def make_report(dest):
    """Generate report.docx (+report.pdf if possible) from runs.csv, via pandoc."""
    md = report_markdown(dest)
    if md is None:
        return
    md_path = os.path.join(dest, 'report.md')
    with open(md_path, 'w') as f:
        f.write(md)
    docx_path = os.path.join(dest, 'report.docx')
    subprocess.run(['pandoc', md_path, '-o', docx_path], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pdf_path = os.path.join(dest, 'report.pdf')
    tectonic = os.path.expanduser('~/.local/bin/tectonic')
    try:
        engine = ['--pdf-engine=' + tectonic] if os.path.exists(tectonic) else []
        subprocess.run(['pandoc', md_path, '-o', pdf_path] + engine, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass   # docx is primary; PDF is best-effort
    os.remove(md_path)


def regenerate_all_reports():
    n = 0
    for dirpath, _dirs, files in os.walk(ROOT):
        if 'runs.csv' in files:
            try:
                make_report(dirpath); n += 1
                print('report:', dirpath, flush=True)
            except Exception as e:
                print('FAILED:', dirpath, repr(e), flush=True)
    print(f'\nRegenerated {n} report(s).')


if __name__ == '__main__':
    if '--report' in sys.argv:
        regenerate_all_reports()
    else:
        run_all()
