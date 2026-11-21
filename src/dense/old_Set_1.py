#!/usr/bin/env python3
"""
Unattended batch runner for the least-squares-initialisation experiments.

Runs (each with a fresh random seed, post-activation, MNIST, SGD lr=0.01,
20 epochs, batch 64 -- the same set-up as the v2 notebook):

    method ii  (2HL->1HL, target=post)   x5
    method v   (3HL->1HL, target=post)   x5
    method vi  (3HL->1HL, target=post)   x5
    method vii (3HL->1HL, target=post)   x5
    method viii(3HL->0HL, linear)        x5     [NEW: 3HL teacher -> linear student]

Results are appended to a CSV (and full accuracy histories to a JSONL) after
*every* run, so partial progress survives a crash / sleep / interruption.

Run it unattended (plugged in, lid open) with:
    caffeinate -i nohup python3 run_LS_batch.py > batch_run.log 2>&1 &
"""
import os, csv, json, time, random, datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ----------------------------------------------------------------------------
# Configuration (shared across all runs)
# ----------------------------------------------------------------------------
CONFIG = {
    'dataset': 'mnist',
    'activation': 'relu',
    'target': 'post',                       # for 1HL-student methods (ii, v, vi, vii)
    'teacher_hidden_2hl': [256, 128],       # method ii
    'teacher_hidden_3hl': [256, 128, 64],   # methods v, vi, vii, viii
    'epochs': int(os.environ.get('LS_EPOCHS', 20)),
    'batch_size': 64,
    'learning_rate': 0.01,
    'weight_decay': 0.0,
    'loss': 'cross_entropy',
    'optimizer': 'sgd',
}

# (method, repetitions)
EXPERIMENTS = [('ii', 5), ('v', 5), ('vi', 5), ('vii', 5), ('viii', 5)]

METHOD_SPEC = {
    'ii':   {'teacher': '2hl', 'layer': 2,    'student': '1hl'},
    'v':    {'teacher': '3hl', 'layer': 1,    'student': '1hl'},
    'vi':   {'teacher': '3hl', 'layer': 2,    'student': '1hl'},
    'vii':  {'teacher': '3hl', 'layer': 3,    'student': '1hl'},
    'viii': {'teacher': '3hl', 'layer': None, 'student': '0hl'},
}

ACTIVATIONS = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'tanh': nn.Tanh,
               'sigmoid': nn.Sigmoid, 'gelu': nn.GELU, 'elu': nn.ELU, 'identity': nn.Identity}
DATASETS = {
    'mnist':         (datasets.MNIST,        (0.1307,),          (0.3081,)),
    'fashion_mnist': (datasets.FashionMNIST, (0.2860,),          (0.3530,)),
    'kmnist':        (datasets.KMNIST,       (0.1918,),          (0.3483,)),
    'cifar10':       (datasets.CIFAR10,      (0.49, 0.48, 0.45), (0.25, 0.24, 0.26)),
}


def pick_device():
    # Default to CPU: for these tiny MLPs the M2 GPU (MPS) is actually slower than
    # the CPU due to kernel-launch/transfer overhead. CUDA (if present) is still
    # auto-used since it's genuinely faster. Force a device with LS_DEVICE=mps|cpu|cuda.
    override = os.environ.get('LS_DEVICE')
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class MLPTeacher(nn.Module):
    def __init__(self, input_dim, hidden_widths, num_classes, act):
        super().__init__()
        dims = [input_dim] + list(hidden_widths)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden_widths))])
        self.out = nn.Linear(dims[-1], num_classes)
        self.act = act()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        for lin in self.hidden_layers:
            x = self.act(lin(x))
        return self.out(x)

    def reps(self, x):
        x = x.view(x.size(0), -1)
        pre, post = [], []
        for lin in self.hidden_layers:
            z = lin(x); h = self.act(z)
            pre.append(z); post.append(h); x = h
        return pre, post, self.out(x)


class OneHL(nn.Module):
    def __init__(self, input_dim, hidden, num_classes, act):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_classes)
        self.act = act()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.fc2(self.act(self.fc1(x)))


class ZeroHL(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc1(x.view(x.size(0), -1))


# ----------------------------------------------------------------------------
# Data / training helpers
# ----------------------------------------------------------------------------
def get_data(name, batch_size):
    ds_cls, mean, std = DATASETS[name]
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_ds = ds_cls('./data', train=True,  download=True, transform=tf)
    test_ds  = ds_cls('./data', train=False, download=True, transform=tf)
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
    raise ValueError(name)


def make_optimizer(name, params, lr, wd):
    opts = {
        'adam': lambda: optim.Adam(params, lr=lr, weight_decay=wd),
        'adamw': lambda: optim.AdamW(params, lr=lr, weight_decay=wd),
        'sgd': lambda: optim.SGD(params, lr=lr, weight_decay=wd),
        'sgd_momentum': lambda: optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd),
        'rmsprop': lambda: optim.RMSprop(params, lr=lr, weight_decay=wd),
        'adagrad': lambda: optim.Adagrad(params, lr=lr, weight_decay=wd),
    }
    return opts[name]()


def evaluate(model, loader, device, num_classes):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def train(model, train_loader, test_loader, device, num_classes, tag=''):
    model.to(device)
    loss_fn, one_hot = make_loss(CONFIG['loss'], num_classes)
    opt = make_optimizer(CONFIG['optimizer'], model.parameters(),
                         CONFIG['learning_rate'], CONFIG['weight_decay'])
    history = {'train_loss': [], 'test_acc': []}
    for epoch in range(1, CONFIG['epochs'] + 1):
        model.train(); running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            target = F.one_hot(y, num_classes).float() if one_hot else y
            opt.zero_grad()
            loss = loss_fn(model(x), target)
            loss.backward(); opt.step()
            running += loss.item() * y.size(0)
        history['train_loss'].append(running / len(train_loader.dataset))
        history['test_acc'].append(evaluate(model, test_loader, device, num_classes))
    return history


# ----------------------------------------------------------------------------
# One experiment
# ----------------------------------------------------------------------------
def run_experiment(method, data, device):
    train_loader, test_loader, ls_loader, INPUT_DIM, NUM_CLASSES = data
    spec = METHOD_SPEC[method]
    ACT = ACTIVATIONS[CONFIG['activation']]
    target_eff = CONFIG['target'] if spec['student'] == '1hl' else 'n/a'

    widths = {'2hl': CONFIG['teacher_hidden_2hl'],
              '3hl': CONFIG['teacher_hidden_3hl']}[spec['teacher']]
    teacher = MLPTeacher(INPUT_DIM, widths, NUM_CLASSES, ACT).to(device)
    teacher_desc = f'{len(widths)}HL ({INPUT_DIM}->' + '->'.join(map(str, widths)) + f'->{NUM_CLASSES})'
    hist_teacher = train(teacher, train_loader, test_loader, device, NUM_CLASSES, 'teacher')
    acc_teacher = hist_teacher['test_acc'][-1]

    # ----- least-squares initialisation (design matrices built on CPU) -----
    teacher.eval()
    X_list, T_list, F_list = [], [], []
    with torch.no_grad():
        for imgs, _ in ls_loader:
            imgs = imgs.to(device)
            X_list.append(imgs.view(imgs.size(0), -1).cpu())
            pre, post, logits = teacher.reps(imgs)
            T_list.append(logits.cpu())
            if spec['student'] == '1hl':
                k = spec['layer']
                rep = pre[k - 1] if CONFIG['target'] == 'pre' else post[k - 1]
                F_list.append(rep.cpu())
    X = torch.cat(X_list).numpy(); T = torch.cat(T_list).numpy()
    n = X.shape[0]; ones = np.ones((n, 1), np.float32); X_tilde = np.hstack([X, ones])

    if spec['student'] == '1hl':
        F1 = torch.cat(F_list).numpy(); hidden = F1.shape[1]
        W1, *_ = np.linalg.lstsq(X_tilde, F1, rcond=None); W1 = W1.T
        W1_init = torch.tensor(W1[:, :INPUT_DIM], dtype=torch.float32)
        b1_init = torch.tensor(W1[:, INPUT_DIM], dtype=torch.float32)
        act_fn = ACTIVATIONS[CONFIG['activation']]()
        with torch.no_grad():
            H_hat = act_fn(torch.tensor(X_tilde @ W1.T, dtype=torch.float32)).numpy()
        Y_tilde = np.hstack([H_hat, ones])
        W3, *_ = np.linalg.lstsq(Y_tilde, T, rcond=None); W3 = W3.T
        W3_init = torch.tensor(W3[:, :hidden], dtype=torch.float32)
        b3_init = torch.tensor(W3[:, hidden], dtype=torch.float32)
        student_desc = f'1HL ({INPUT_DIM}->{hidden}->{NUM_CLASSES})'

        def make_ls():
            m = OneHL(INPUT_DIM, hidden, NUM_CLASSES, ACT)
            with torch.no_grad():
                m.fc1.weight.copy_(W1_init); m.fc1.bias.copy_(b1_init)
                m.fc2.weight.copy_(W3_init); m.fc2.bias.copy_(b3_init)
            return m

        def make_rand():
            return OneHL(INPUT_DIM, hidden, NUM_CLASSES, ACT)
    else:
        W, *_ = np.linalg.lstsq(X_tilde, T, rcond=None); W = W.T
        W_init = torch.tensor(W[:, :INPUT_DIM], dtype=torch.float32)
        b_init = torch.tensor(W[:, INPUT_DIM], dtype=torch.float32)
        student_desc = f'0HL linear ({INPUT_DIM}->{NUM_CLASSES})'

        def make_ls():
            m = ZeroHL(INPUT_DIM, NUM_CLASSES)
            with torch.no_grad():
                m.fc1.weight.copy_(W_init); m.fc1.bias.copy_(b_init)
            return m

        def make_rand():
            return ZeroHL(INPUT_DIM, NUM_CLASSES)

    model_ls = make_ls().to(device)
    acc_ls_init = evaluate(model_ls, test_loader, device, NUM_CLASSES)
    hist_ls = train(model_ls, train_loader, test_loader, device, NUM_CLASSES, 'student-LS')
    acc_ls = hist_ls['test_acc'][-1]

    model_rand = make_rand().to(device)
    acc_rand_init = evaluate(model_rand, test_loader, device, NUM_CLASSES)
    hist_rand = train(model_rand, train_loader, test_loader, device, NUM_CLASSES, 'student-rand')
    acc_rand = hist_rand['test_acc'][-1]

    return {
        'method': method, 'target': target_eff, 'teacher_desc': teacher_desc,
        'student_desc': student_desc, 'teacher': round(acc_teacher, 2),
        'ls_init_pre': round(acc_ls_init, 2), 'ls_final': round(acc_ls, 2),
        'rand_init_pre': round(acc_rand_init, 2), 'rand_final': round(acc_rand, 2),
        'ls_minus_rand': round(acc_ls - acc_rand, 2),
        'history': {'teacher': hist_teacher['test_acc'],
                    'ls': hist_ls['test_acc'], 'rand': hist_rand['test_acc']},
    }


# ----------------------------------------------------------------------------
# Batch driver
# ----------------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.environ.get('LS_OUTDIR', os.path.join(here, 'batch_results'))
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, 'results.csv')
    jsonl_path = os.path.join(outdir, 'runs.jsonl')
    summary_path = os.path.join(outdir, 'summary.txt')

    COLS = ['timestamp', 'method', 'target', 'seed', 'dataset', 'activation', 'optimizer',
            'loss', 'lr', 'epochs', 'teacher_desc', 'student_desc', 'teacher',
            'ls_init_pre', 'ls_final', 'rand_init_pre', 'rand_final', 'ls_minus_rand', 'seconds']

    device = pick_device()
    total = sum(r for _, r in EXPERIMENTS)
    print(f'=== LS batch: {total} runs on device={device} | epochs={CONFIG["epochs"]} ===')
    print(f'Output -> {outdir}')

    print('Loading dataset once (downloads MNIST on first run)...')
    data = get_data(CONFIG['dataset'], CONFIG['batch_size'])
    print(f'Dataset ready: input_dim={data[3]} classes={data[4]}\n')

    write_header = not os.path.exists(csv_path)
    done, t0 = 0, time.time()
    results = []
    for method, reps in EXPERIMENTS:
        for r in range(1, reps + 1):
            done += 1
            seed = random.SystemRandom().randint(0, 2**31 - 1)
            torch.manual_seed(seed); np.random.seed(seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(seed)
            tstart = time.time()
            stamp = datetime.datetime.now().isoformat(timespec='seconds')
            print(f'[{done}/{total}] method {method} rep {r}/{reps} seed={seed} ...', flush=True)
            try:
                res = run_experiment(method, data, device)
            except Exception as e:
                print(f'    !! run failed: {e!r}', flush=True)
                continue
            secs = round(time.time() - tstart, 1)
            row = {'timestamp': stamp, 'method': method, 'target': res['target'], 'seed': seed,
                   'dataset': CONFIG['dataset'], 'activation': CONFIG['activation'],
                   'optimizer': CONFIG['optimizer'], 'loss': CONFIG['loss'],
                   'lr': CONFIG['learning_rate'], 'epochs': CONFIG['epochs'],
                   'teacher_desc': res['teacher_desc'], 'student_desc': res['student_desc'],
                   'teacher': res['teacher'], 'ls_init_pre': res['ls_init_pre'],
                   'ls_final': res['ls_final'], 'rand_init_pre': res['rand_init_pre'],
                   'rand_final': res['rand_final'], 'ls_minus_rand': res['ls_minus_rand'],
                   'seconds': secs}
            # append to CSV immediately (flush so progress survives interruption)
            with open(csv_path, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=COLS)
                if write_header:
                    w.writeheader(); write_header = False
                w.writerow(row); f.flush()
            with open(jsonl_path, 'a') as f:
                f.write(json.dumps({**row, 'history': res['history']}) + '\n'); f.flush()
            results.append(row)
            elapsed = time.time() - t0
            eta = elapsed / done * (total - done)
            print(f'    teacher={res["teacher"]:.2f}  LS_init={res["ls_init_pre"]:.2f}  '
                  f'LS_final={res["ls_final"]:.2f}  rand_final={res["rand_final"]:.2f}  '
                  f'gap={res["ls_minus_rand"]:+.2f}  ({secs:.0f}s, ETA {eta/60:.1f} min)', flush=True)

    # summary: mean +/- std per (method, target)
    lines = [f'LS batch summary  ({datetime.datetime.now().isoformat(timespec="seconds")})',
             f'device={device}  epochs={CONFIG["epochs"]}  dataset={CONFIG["dataset"]}', '']
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        groups[(r['method'], r['target'])].append(r)
    for (m, tg), rs in groups.items():
        lsf = np.array([r['ls_final'] for r in rs]); rdf = np.array([r['rand_final'] for r in rs])
        gap = np.array([r['ls_minus_rand'] for r in rs])
        lines.append(f"method {m:<5} target {tg:<5} | {len(rs)} runs | "
                     f"LS {lsf.mean():.2f}+/-{lsf.std():.2f} | rand {rdf.mean():.2f}+/-{rdf.std():.2f} | "
                     f"gap {gap.mean():+.3f}+/-{gap.std():.3f}")
    summary = '\n'.join(lines)
    with open(summary_path, 'w') as f:
        f.write(summary + '\n')
    print('\n' + summary)
    print(f'\nDONE in {(time.time()-t0)/60:.1f} min. Results in {outdir}')


if __name__ == '__main__':
    main()
