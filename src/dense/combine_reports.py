#!/usr/bin/env python3
"""For each architecture folder (e.g. .../Set_k/2HL-->1HL/), write ONE
combined_report.docx containing a SINGLE table: one row per tuple, summary stats."""
import os, csv, glob, re, statistics as st
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = "/Users/kiro/Desktop/NN experiments/LS initialisation/Dense Layer Experiments"

def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs: return ("", "")
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)

def fmt(m, s):
    return f"{m:.2f} ± {s:.2f}" if m != "" else "—"

def tuple_key(name):
    nums = re.findall(r"\d+", name)
    return [int(x) for x in nums] if nums else [0]

arch_dirs = sorted({os.path.dirname(os.path.dirname(p))
                    for p in glob.glob(os.path.join(ROOT, "*", "*", "Set_*", "*HL-->*HL", "*", "runs.csv"))})

hdr = ["Tuple", "n", "Teacher", "Student init", "LS final", "Random final", "Gap", "Div"]
made = 0
for arch in arch_dirs:
    csvs = sorted(glob.glob(os.path.join(arch, "*", "runs.csv")),
                  key=lambda p: tuple_key(os.path.basename(os.path.dirname(p))))
    rows = []
    for path in csvs:
        tup = os.path.basename(os.path.dirname(path))
        data = list(csv.DictReader(open(path)))
        if not data:
            continue
        col = lambda k: [float(r[k]) for r in data]
        tm, ts = ms(col("teacher_final")); pm, ps = ms(col("student_pre"))
        sm, ss = ms(col("student_final")); rm, rs = ms(col("random_final"))
        gm, gs = ms(col("gap"))
        # Flag reps where the LS student ends up well below its own random
        # baseline (gap < -5 pp) — dataset-relative, so it works on CIFAR too.
        div = sum(1 for v in col("gap") if v < -5.0)
        rows.append([tup, str(len(data)), fmt(tm, ts), fmt(pm, ps),
                     fmt(sm, ss), fmt(rm, rs), f"{gm:+.2f} ± {gs:.2f}",
                     str(div) if div else ""])
    if not rows:
        continue

    rel = os.path.relpath(arch, ROOT)
    doc = Document()
    doc.add_heading(rel.replace(os.sep, "  ·  "), level=0)
    doc.add_paragraph("Mean ± std over reps. Gap = student_final − random_final "
                      "(LS advantage, pp). Student init = accuracy right after LS "
                      "initialisation, before training. Div = reps where the LS "
                      "student ended ≥5 pp below its own random baseline (gap < −5).")
    table = doc.add_table(rows=1, cols=len(hdr))
    table.style = "Light Grid Accent 1"
    for c, h in enumerate(hdr):
        cell = table.rows[0].cells[c]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs: run.bold = True
    for r in rows:
        cells = table.add_row().cells
        for c, v in enumerate(r):
            cells[c].text = v
            for p in cells[c].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs: run.font.size = Pt(9)
    dest = os.path.join(arch, "combined_report.docx")
    doc.save(dest)
    made += 1
    print(f"{len(rows):2d} tuples -> {os.path.relpath(dest, ROOT)}")

print(f"\nwrote {made} combined_report.docx files (single table each)")
