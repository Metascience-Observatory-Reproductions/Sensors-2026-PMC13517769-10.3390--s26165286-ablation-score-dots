"""Consistency checks on Figure 6 and Tables 5-7 that need no generator knowledge beyond the
seed-42 comparison already made in replay.py. Reads the CSV files of this repository; the box
check (6) also needs sources/10.3390--s26165286.pdf and is skipped when it is absent.

Run:  python checks.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAME = "Sensors-2026-PMC13517769-10.3390--s26165286-ablation-score-dots"
METRICS = ["Acc.", "Macro-F1", "AUC", "PR-AUC", "Conf."]
PDF = HERE / "sources" / "10.3390--s26165286.pdf"
PT = 0.01  # tolerance in PDF points


def read(path):
    with open(HERE / path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


dots = read(f"{NAME}.csv")
t7 = read("table7.csv")
axes = read("axes.csv")
yt = [(float(r["pt"]), float(r["tick_label"])) for r in axes if r["axis"] == "y"]
pt_per_unit = abs(np.polyfit([t[1] for t in yt], [t[0] for t in yt], 1)[0])
box = defaultdict(list)
for r in dots:
    box[(r["metric"], r["variant"])].append(r)
keys = list(box)
variants = [r["Variant"] for r in t7]
mean = np.array([[float(r[f"{m} mean"]) for m in METRICS] for r in t7])
sd = np.array([[float(r[f"{m} SD"]) for m in METRICS] for r in t7])
vals = {k: np.array([float(r["value"]) for r in box[k]]) for k in keys}

print("1. Dots read from the figure")
print(f"   {len(dots)} dots in {len(box)} boxes (5 metrics x 10 variants); dots per box: "
      f"{sorted({len(v) for v in box.values()})}")

print("2. Table 7 mean and SD against the mean and SD of the 30 plotted dots of each box")
n_mean = n_sd = n_both = 0
dm, ds = [], []
for j, k in enumerate(keys):
    m, v = j // 10, j % 10
    sm, ss = vals[k].mean(), vals[k].std(ddof=1)
    okm, oks = round(sm, 3) == round(mean[v][m], 3), round(ss, 3) == round(sd[v][m], 3)
    n_mean += okm
    n_sd += oks
    n_both += okm and oks
    dm.append(sm - mean[v][m])
    ds.append(ss - sd[v][m])
print(f"   dot mean equals the Table 7 mean at 3 decimals in {n_mean} of 50 boxes; dot SD equals the "
      f"Table 7 SD in {n_sd} of 50; both in {n_both} of 50")
print(f"   dot mean minus Table 7 mean: from {min(dm):+.4f} to {max(dm):+.4f}; "
      f"dot SD minus Table 7 SD: from {min(ds):+.4f} to {max(ds):+.4f}")
z = np.concatenate([(vals[k] - mean[j % 10][j // 10]) / sd[j % 10][j // 10] for j, k in enumerate(keys)])
print(f"   standardised with the Table 7 values the 1500 dots have mean {z.mean():+.3f} and SD {z.std(ddof=1):.3f}")

print("3. The seed-42 reading against other seeds (first box: 30 dots of "
      "w/o Theory-Guided Textual Encoding, Acc.)")
first = vals[keys[0]]


def first_box(seed):
    rs = np.random.RandomState(seed)
    return mean[0][0] + sd[0][0] * rs.standard_normal(30)


hits = [s for s in range(100000) if np.abs(first_box(s) - first).max() * pt_per_unit <= PT]
print(f"   seeds 0-99999 whose first 30 draws reproduce the first box within {PT} pt: {hits}")

print("4. The loop order matters (metric-major instead of variant-major would give other blocks)")
np.random.seed(42)
alt = {}
for m in range(5):
    for v in range(10):
        alt[(m, v)] = np.random.normal(mean[v][m], sd[v][m], 30)
n_alt = sum(int(np.abs(alt[(j // 10, j % 10)] - vals[k]).max() * pt_per_unit <= PT) for j, k in enumerate(keys))
print(f"   boxes reproduced with the metric-major order: {n_alt} of 50 (variant-major: 50 of 50, see replay.py)")

print("5. Methods versus the number of dots")
print("   Methods: 'Student-level grouped five-fold cross-validation was further employed ... In each run, one")
print("   student group was held out for testing' (5 runs); Figure 6 shows 30 dots per box and the text does not")
print("   say what a dot is. Dots per box here:", sorted({len(v) for v in box.values()}))

print("6. Boxes and medians drawn in the figure against the plotted dots")
if PDF.exists():
    import fitz
    page = fitz.open(str(PDF))[25]
    meds, boxes = [], []
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group") or "items" not in d or "rect" not in d:
            continue
        r, ops = d["rect"], [it[0] for it in d["items"]]
        if d["type"] == "s" and ops == ["l"] and r.height == 0 and abs(r.width - 4.77) < 0.01:
            meds.append(((r.x0 + r.x1) / 2, r.y0))
        if d["type"] == "f" and ops == ["l"] * 4 and abs(r.width - 4.77) < 0.01:
            boxes.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
    worst = 0.0
    for k in keys:
        ys = np.array([float(r["y_pt"]) for r in box[k]])
        xs = np.mean([float(r["x_pt"]) for r in box[k]])
        m = min(meds, key=lambda t: abs(t[0] - xs))
        b = min(boxes, key=lambda t: abs(t[0] - xs))
        worst = max(worst, abs(np.median(ys) - m[1]), abs(np.percentile(ys, 25) - b[1]),
                    abs(np.percentile(ys, 75) - b[2]))
    print(f"   {len(meds)} median lines and {len(boxes)} boxes; largest difference between the drawn median / "
          f"quartiles and those of the dots: {worst:.4f} pt (the box plot was drawn from these 1500 values)")
else:
    print("   skipped (article PDF not in sources/)")

print("7. Tables 5, 6 and 7: the MLBS-Net row")
t5, t6 = read("table5.csv"), read("table6.csv")
r5 = [r for r in t5 if r["Method"] == "MLBS-Net"][0]
r6 = [r for r in t6 if r["Method"] == "MLBS-Net"][0]
full = t7[-1]
for label, a, b in (("Acc.", r5["Accuracy mean"], full["Acc. mean"]), ("Macro-F1", r5["Macro-F1 mean"], full["Macro-F1 mean"]),
                    ("AUC", r6["AUC mean"], full["AUC mean"]), ("PR-AUC", r6["PR-AUC mean"], full["PR-AUC mean"])):
    print(f"   {label}: Table 5/6 {a} vs Table 7 'Full MLBS-Net' {b}: {'equal' if a == b else 'DIFFERENT'}")
print(f"   Conf.: Table 5 {r5['Conf. mean']} ± {r5['Conf. SD']}, Table 6 {r6['Conf. mean']} ± {r6['Conf. SD']}, "
      f"Table 7 {full['Conf. mean']} ± {full['Conf. SD']}")

print("8. Section 4.4 text against Table 7 (first variant)")
print(f"   text: 'Acc. and Macro-F1 ... 0.831 ± 0.009 and 0.808 ± 0.010'; Table 7: {t7[0]['Acc. mean']} ± "
      f"{t7[0]['Acc. SD']} and {t7[0]['Macro-F1 mean']} ± {t7[0]['Macro-F1 SD']}")

print("9. Table 7: the standard deviations (all printed to 3 decimals) of the 50 cells")
print(f"   values used as generator parameters: {sorted({float(x) for x in sd.ravel()})}")
