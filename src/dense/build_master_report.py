#!/usr/bin/env python3
"""Aggregate every runs.csv under the LS-init tree into ONE master Word doc:
a single summary table, one row per experiment, for side-by-side comparison."""
import os, csv, glob, re, statistics as st
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = "/Users/kiro/Desktop/NN experiments/LS initialisation/Dense Layer Experiments"
OUT  = os.path.join(ROOT, "MASTER_report.docx")

def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs: return ("", "")
    m = st.mean(xs)
    s = st.stdev(xs) if len(xs) > 1 else 0.0
    return (m, s)

rows = []
for path in glob.glob(os.path.join(ROOT, "*", "*", "Set_*", "*HL-->*HL", "*", "runs.csv")):
    rel = os.path.relpath(path, ROOT)
    parts = rel.split(os.sep)              # DATASET/ACT/Set_k/ARCH/(tuple)/runs.csv
    dataset, act, set_k, arch, tup = parts[0], parts[1], parts[2], parts[3], parts[4]
    with open(path) as f:
        data = list(csv.DictReader(f))
    if not data:
        continue
    g  = [float(r["gap"]) for r in data]
    sf = [float(r["student_final"]) for r in data]
    rf = [float(r["random_final"]) for r in data]
    tf = [float(r["teacher_final"]) for r in data]
    sp = [float(r["student_pre"]) for r in data]
    gm, gs = ms(g); sm, ss = ms(sf); rm, rs = ms(rf)
    tm, ts = ms(tf); pm, ps = ms(sp)
    diverged = sum(1 for v in sf if v < 50.0)   # collapsed-student runs
    rows.append(dict(dataset=dataset, act=act, set_k=set_k, arch=arch, tup=tup,
                     n=len(data), tm=tm, ts=ts, pm=pm, ps=ps,
                     sm=sm, ss=ss, rm=rm, rs=rs, gm=gm, gs=gs,
                     diverged=diverged))

# sort for easy scanning
order = {"MNIST":0, "FashionMNIST":1, "CIFAR10":2}
rows.sort(key=lambda r: (order.get(r["dataset"], 9), r["act"], r["set_k"], r["arch"], r["tup"]))

doc = Document()
doc.add_heading("LS-Initialisation — Master Results", level=0)
doc.add_paragraph(f"All {len(rows)} experiments aggregated from runs.csv. "
                  "Teacher = trained teacher accuracy. Student init = student accuracy "
                  "immediately after LS initialisation, before any training. "
                  "Gap = student_final − random_final (LS advantage, percentage points). "
                  "Values are mean ± std over reps. 'Div' = runs where the student "
                  "collapsed (final acc < 50%); a non-zero count means that row's "
                  "mean is contaminated and should be re-checked.")

hdr = ["Dataset", "Act", "Set", "Arch", "Tuple", "n",
       "Teacher", "Student init", "LS final", "Random final", "Gap", "Div"]
table = doc.add_table(rows=1, cols=len(hdr))
table.style = "Light Grid Accent 1"
for c, h in enumerate(hdr):
    cell = table.rows[0].cells[c]
    cell.text = h
    for p in cell.paragraphs:
        for run in p.runs: run.bold = True

def fmt(m, s):
    return f"{m:.2f} ± {s:.2f}" if m != "" else "—"

for r in rows:
    cells = table.add_row().cells
    vals = [r["dataset"], r["act"].split("_")[0], r["set_k"].replace("Set_", ""),
            r["arch"], r["tup"], str(r["n"]),
            fmt(r["tm"], r["ts"]), fmt(r["pm"], r["ps"]),
            fmt(r["sm"], r["ss"]), fmt(r["rm"], r["rs"]),
            f"{r['gm']:+.2f} ± {r['gs']:.2f}",
            str(r["diverged"]) if r["diverged"] else ""]
    for c, v in enumerate(vals):
        cells[c].text = v
        for p in cells[c].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs: run.font.size = Pt(8)

doc.save(OUT)
print(f"wrote {OUT}  ({len(rows)} rows)")
