#!/usr/bin/env python3
"""Diagnostic: per-epoch trajectory of a failing CIFAR tuple vs a working one,
to tell 'smooth descent into a bad basin' from 'mid-training divergence'.
Reuses mothership's own functions so it matches the real runs exactly."""
import os, sys, argparse
import numpy as np, torch
import mothership as M

def run(dataset, activation, set_k, tup, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    M.ACT_CLS = M.ACTIVATIONS[activation][0]
    act_cls = M.ACT_CLS
    hp = M.SETS[set_k]
    data = M._load_data(dataset)
    train_loader, test_loader, ls_loader, IN, NC = data
    N, MM, tw = M.parse_tuple(tup, hp['widths'])

    teacher = M.MLP(IN, tw, NC, act_cls)
    th = M.train(teacher, train_loader, test_loader, "cpu", NC, hp, hp['teacher_lr'], hp['teacher_epochs'])
    print(f"teacher final={th[-1]:.2f}")

    sw, params = M.ls_initialise(teacher, tup, ls_loader, IN, NC, act_cls, "cpu")
    wnorms = [f"{W.norm().item():.1f}" for W, b in params]
    print(f"student widths={sw}  LS weight L2 norms per layer=[{', '.join(wnorms)}]")

    def student(init):
        m = M.MLP(IN, sw, NC, act_cls)
        if init:
            with torch.no_grad():
                for lin, (W, b) in zip(m.linears, params):
                    lin.weight.copy_(W); lin.bias.copy_(b)
        return m

    ls = student(True);  rand = student(False)
    print(f"LS   pre-train acc = {M.evaluate(ls,   test_loader, 'cpu'):.2f}")
    print(f"rand pre-train acc = {M.evaluate(rand, test_loader, 'cpu'):.2f}")
    hl = M.train(ls,   train_loader, test_loader, "cpu", NC, hp, hp['student_lr'], hp['student_epochs'])
    hr = M.train(rand, train_loader, test_loader, "cpu", NC, hp, hp['student_lr'], hp['student_epochs'])

    print("\nepoch   LS_student   random_student")
    for e, (a, b) in enumerate(zip(hl, hr), 1):
        mark = "  <-- min" if a == min(hl) else ""
        print(f"{e:5d}   {a:8.2f}     {b:8.2f}{mark}")
    print(f"\nLS:   min={min(hl):.2f} (ep {hl.index(min(hl))+1})  final={hl[-1]:.2f}")
    print(f"rand: min={min(hr):.2f} (ep {hr.index(min(hr))+1})  final={hr[-1]:.2f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--act", default="relu")
    p.add_argument("--set", type=int, default=4)
    p.add_argument("--tup", default="3,2")
    p.add_argument("--seed", type=int, default=12345)
    a = p.parse_args()
    tup = tuple(int(x) for x in a.tup.split(","))
    print(f"=== {a.dataset} {a.act} Set {a.set} tuple {tup} seed {a.seed} ===")
    run(a.dataset, a.act, a.set, tup, a.seed)
