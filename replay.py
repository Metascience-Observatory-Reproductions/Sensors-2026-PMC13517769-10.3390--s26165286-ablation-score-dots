"""Regenerate the dots of Figure 6 with NumPy only and compare them with the plotted dots.

Recipe (NumPy legacy global generator, seed 42, one stream, in this order):
  1. for each model variant of Table 7 (10, top to bottom), for each metric (5: Acc., Macro-F1,
     AUC, PR-AUC, Conf.): 30 draws of np.random.normal(mean, SD) with that cell's mean and SD
     as printed in Table 7 (normal draws 150 * variant + 30 * metric to +29 of the stream), giving the
     "Performance Score" (y value) of the 30 dots of that box;
  2. then, for each metric, for each variant (the order in which the figure is drawn), 30 draws of
     np.random.uniform(-0.015, 0.015), the sideways offset of the dots from the box centre
     in category units (1 category = 59.62 pt, boxes 0.08 apart).

Inputs: <name>.csv (the dots read out of the PDF by extract_figure_points.py, y in axis units
and x in pt), table7.csv (Table 7 transcribed) and axes.csv (x tick positions).
A dot counts as reproduced when its published position is within 0.01 pt of the generated one
(vector coordinates in the PDF are stored to about 0.0001 pt).
Writes compare.csv (published, generated = exact generator output, diff = published - generated)
and exits non-zero unless every dot is reproduced in both coordinates.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAME = "Sensors-2026-PMC13517769-10.3390--s26165286-ablation-score-dots"
METRICS = ["Acc.", "Macro-F1", "AUC", "PR-AUC", "Conf."]
TOL_PT = 0.01   # tolerance in PDF points, both axes
N = 30


def read(path):
    with open(HERE / path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    dots = read(f"{NAME}.csv")
    table7 = read("table7.csv")
    axes = read("axes.csv")
    yt = [(float(r["pt"]), float(r["tick_label"])) for r in axes if r["axis"] == "y"]
    pt_per_unit = abs(np.polyfit([t[1] for t in yt], [t[0] for t in yt], 1)[0])
    xt = [float(r["pt"]) for r in axes if r["axis"] == "x"]
    cat_pt = (xt[-1] - xt[0]) / 4
    variants = [r["Variant"] for r in table7]
    mean = [[float(r[f"{m} mean"]) for m in METRICS] for r in table7]
    sd = [[float(r[f"{m} SD"]) for m in METRICS] for r in table7]

    np.random.seed(42)
    # 1. scores: variant-major, then metric
    score = [[np.random.normal(mean[v][m], sd[v][m], N) for m in range(5)] for v in range(10)]
    # 2. sideways offsets, in plotting order: metric-major, then variant
    jit = [[np.random.uniform(-0.015, 0.015, N) for v in range(10)] for m in range(5)]

    by_box = {}
    for r in dots:
        by_box.setdefault((r["metric"], r["variant"]), []).append(r)
    assert len(by_box) == 50 and all(len(b) == N for b in by_box.values())
    box_order = list(by_box)          # box order = drawing order: metric-major, variant inner
    rows, ny, nx = [], 0, 0
    worst_y = worst_x = 0.0
    for j, key in enumerate(box_order):
        m, v = j // 10, j % 10
        assert key[0] == METRICS[m]
        for i, r in enumerate(by_box[key]):
            gy = score[v][m][i]
            gx = xt[0] + cat_pt * (m + (-0.36 + 0.08 * v) + jit[m][v][i])
            py, px = float(r["value"]), float(r["x_pt"])
            dy, dx = py - gy, px - gx
            oky = abs(dy) * pt_per_unit <= TOL_PT
            okx = abs(dx) <= TOL_PT
            ny += oky
            nx += okx
            worst_y, worst_x = max(worst_y, abs(dy) * pt_per_unit), max(worst_x, abs(dx))
            rows.append({"metric": key[0], "variant": key[1], "dot": r["dot"],
                         "normal_draw": 150 * v + 30 * m + i, "value_published": r["value"],
                         "value_generated": repr(float(gy)), "value_diff": fmt(dy),
                         "uniform_draw": 30 * j + i, "x_pt_published": r["x_pt"],
                         "x_pt_generated": repr(float(gx)), "x_pt_diff": fmt(dx)})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"y values: largest |published - generated| = {worst_y:.5f} pt "
          f"({worst_y / pt_per_unit:.2e} score units); x positions: largest = {worst_x:.5f} pt")
    total = len(rows)
    print(f"{ny + nx} of {2 * total} plotted coordinates reproduced "
          f"({ny} of {total} y values from np.random.normal, {nx} of {total} x positions from "
          f"np.random.uniform; seed 42, tolerance {TOL_PT} pt)")
    sys.exit(0 if ny == total and nx == total else 1)


if __name__ == "__main__":
    main()
