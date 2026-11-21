"""Read the 1500 plotted dots of Figure 6 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as sources/10.3390--s26165286.pdf
(open access, not redistributed with this repository). Writes the two CSV files that the other
scripts read:

  axes.csv     the y-axis tick marks of Figure 6 (PDF y coordinate in pt and tick label)
  <name>.csv   one row per plotted dot: metric, model variant, dot number within its box,
               drawing order, PDF x and y coordinates (pt), and the value read off the y axis
               ("Performance Score")

How it works: every dot of this matplotlib/seaborn figure is a small filled circle (about 1.21 pt
wide, six Bezier curves) on page 26. Its centre is the centre of its bounding box. The y axis is
calibrated from the seven tick marks (a short horizontal line left of the axis, with its numeric
label): value = a + b * y_pt, by least squares (the largest tick residual is printed). The metric
of a dot is the x tick label nearest to it; the variant is its position in the group of ten
boxes (box spacing 4.77 pt), which is also the order of the figure legend. Dots are kept in
drawing order, which is the order of the rows of the plotted data.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26165286.pdf"
OUT = HERE / "Sensors-2026-PMC13517769-10.3390--s26165286-ablation-score-dots.csv"
AXES = HERE / "axes.csv"
PAGE = 26
METRICS = ["Acc.", "Macro-F1", "AUC", "PR-AUC", "Conf."]
# legend of Figure 6, top to bottom (the order of the ten boxes inside every metric group)
VARIANTS = ["w/o Textual Encoding", "w/o Behavior Modeling", "w/o Reliability Est.",
            "w/o Cross-Modal Int.", "w/o Multitask Learning", "w/o Theory Consist.",
            "w/o Quality Cue", "w/o Teacher Feedback", "Text + Behavior Only", "Full MLBS-Net"]


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    text = page.get_text()
    for v in VARIANTS:
        assert v in text, f"legend label {v!r} not found on the page"
    dots, ticks, xticks = [], [], []
    order = 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group") or "items" not in d or "rect" not in d:
            continue
        order += 1
        r, ops = d["rect"], [it[0] for it in d["items"]]
        if d["type"] == "f" and ops.count("c") >= 4 and abs(r.width - 1.21) < 0.05 and abs(r.height - 1.21) < 0.05:
            dots.append((order, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d["type"] == "fs" and ops == ["l"] and abs(r.width - 1.206) < 0.01 and r.height == 0:
            ticks.append((r.x0, r.y0))          # y tick marks (left of the axis)
        elif d["type"] == "fs" and ops == ["l"] and abs(r.height - 1.207) < 0.01 and r.width == 0:
            xticks.append(r.x0)                 # x tick marks (below the axis)
    words = page.get_text("words")
    pts = []
    for x, y in ticks:
        lab = [w[4] for w in words if abs((w[1] + w[3]) / 2 - y) < 4 and x - 30 < w[2] < x + 1
               and re.fullmatch(r"0\.\d+", w[4])]
        if lab:
            pts.append((y, float(lab[0])))
    pts.sort()
    y = np.array([p[0] for p in pts])
    v = np.array([p[1] for p in pts])
    b, a = np.polyfit(y, v, 1)
    print(f"y axis: {len(pts)} ticks, value = {a:.6f} + {b:.8f} * y_pt, "
          f"largest tick residual {np.abs(a + b * y - v).max():.2e}")
    xt = sorted(xticks)
    assert len(xt) == 5 and len(dots) == 1500, (len(xt), len(dots))
    spacing = 4.77
    rows = []
    count = {}
    for order, x, yy in dots:
        m = int(np.argmin([abs(x - t) for t in xt]))
        k = int(round((x - xt[m]) / spacing + 4.5))
        key = (m, k)
        count[key] = count.get(key, 0) + 1
        rows.append({"figure": "Figure 6", "page": PAGE, "metric": METRICS[m], "variant": VARIANTS[k],
                     "dot": count[key], "draw_order": order, "x_pt": f"{x:.4f}", "y_pt": f"{yy:.4f}",
                     "value": f"{a + b * yy:.7f}"})
    assert len(count) == 50 and set(count.values()) == {30}, sorted(set(count.values()))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["axis", "pt", "tick_label"])
        for yy, vv in pts:
            w.writerow(["y", f"{yy:.3f}", f"{vv:.2f}"])
        for xx, lab in zip(xt, METRICS):
            w.writerow(["x", f"{xx:.3f}", lab])
    print(f"wrote {OUT.name}: {len(rows)} dots in {len(count)} boxes (30 dots each); wrote {AXES.name}")


if __name__ == "__main__":
    main()
