"""Overlay the generated values on Figure 6 of the article PDF.

Left: the figure as published. Right: the same figure with
  - every dot that replay.py reproduces circled in red,
  - the generated value (np.random.normal(Table 7 mean, SD), seed 42) drawn as a black cross at the
    dot's own x position and the y position of the generated value,
  - dots that are not reproduced circled in grey (there are none when replay.py passes),
  - the first box of every metric labelled with its draws and constants.

Writes overlays/figure_6_overlay.png and a close-up overlays/figure_6_zoom_full_mlbs_net_acc.png.
Needs PyMuPDF, NumPy and matplotlib, the article PDF in sources/ and compare.csv (run replay.py first).
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
NAME = "Sensors-2026-PMC13517769-10.3390--s26165286-ablation-score-dots"
PDF = HERE / "sources" / "10.3390--s26165286.pdf"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
METRICS = ["Acc.", "Macro-F1", "AUC", "PR-AUC", "Conf."]
TOL_PT = 0.01


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    cmp_ = {(r["metric"], r["variant"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    axes = list(csv.DictReader(open(HERE / "axes.csv")))
    yt = [(float(r["pt"]), float(r["tick_label"])) for r in axes if r["axis"] == "y"]
    slope, icpt = np.polyfit([t[1] for t in yt], [t[0] for t in yt], 1)       # y_pt = icpt + slope * value
    t7 = list(csv.DictReader(open(HERE / "table7.csv")))
    d = []
    for r in csv.DictReader(open(HERE / f"{NAME}.csv")):
        g = cmp_[(r["metric"], r["variant"], r["dot"])]
        gen = float(g["value_generated"])
        ok = abs(float(g["value_diff"])) * abs(slope) <= TOL_PT
        d.append({"metric": r["metric"], "variant": r["variant"], "dot": int(r["dot"]), "x": float(r["x_pt"]),
                  "y": float(r["y_pt"]), "ok": ok, "y_gen": icpt + slope * gen,
                  "diff_pt": abs(float(g["value_diff"])) * abs(slope)})
    n_ok = sum(r["ok"] for r in d)
    page = fitz.open(PDF)[25]
    clip = fitz.Rect(140, 560, 566, 762)
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    ok = [r for r in d if r["ok"]]
    bad = [r for r in d if not r["ok"]]
    xy = lambda rows, k="y": ([r["x"] for r in rows], [r[k] for r in rows])

    fig, axs = plt.subplots(1, 2, figsize=(17.5, 4.9), dpi=200)
    for ax in axs:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axs[0].set_title("Figure 6 as published", fontsize=11)
    axs[1].set_title(f"Figure 6: {n_ok} of {len(d)} dots reproduced by NumPy seed 42; normal(Table 7 mean, SD)",
                     fontsize=11)
    ax = axs[1]
    if bad:
        ax.scatter(*xy(bad), s=26, facecolors="none", edgecolors="0.55", linewidths=0.7)
    ax.scatter(*xy(ok), s=15, facecolors="none", edgecolors="#d62728", linewidths=0.5)
    ax.scatter(*xy(ok, "y_gen"), s=7, marker="+", color="black", linewidths=0.4)
    for m, metric in enumerate(METRICS):
        # first variant of the metric: stream block 30 * m
        col = [r for r in ok if r["metric"] == metric and r["variant"] == "w/o Textual Encoding"]
        if col:
            mu, sd = t7[0][f"{metric} mean"], t7[0][f"{metric} SD"]
            ax.annotate(f"draws {30 * m}-{30 * m + 29}\n{mu} + {sd} z", (np.mean([r["x"] for r in col]), 562.5),
                        ha="center", va="top", fontsize=5.2, color="#d62728",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#d62728", lw=0.4, alpha=0.92))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value (mean + SD z)"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, 0.045, f"largest |published - generated| in this figure: {max(r['diff_pt'] for r in ok):.4f} pt "
             f"({max(r['diff_pt'] for r in ok) / abs(slope):.1e} score units); box (variant v, metric m) = normal draws "
             f"150 v + 30 m to +29", ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.92, bottom=0.11, wspace=0.02)
    fig.savefig(OUT / "figure_6_overlay.png")
    plt.close(fig)

    # close-up: Full MLBS-Net, Acc. (a box of 30 dots) with the generated crosses
    col = [r for r in ok if r["metric"] == "Acc." and r["variant"] == "Full MLBS-Net"]
    cx, cy = xy(col)
    zc = fitz.Rect(min(cx) - 8, min(cy) - 8, max(cx) + 8, max(cy) + 8)
    zimg = render(page, zc)
    fz, axz = plt.subplots(figsize=(4, 4 * zc.height / zc.width + 0.6), dpi=250)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter(cx, cy, s=90, facecolors="none", edgecolors="#d62728", linewidths=0.8)
    axz.scatter(*xy(col, "y_gen"), s=60, marker="+", color="black", linewidths=0.8)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title("Figure 6, Full MLBS-Net, Acc. (close-up)\nred ring = published dot, black + = 0.872 + 0.006 z, draws 1350-1379",
                  fontsize=7)
    fz.tight_layout()
    fz.savefig(OUT / "figure_6_zoom_full_mlbs_net_acc.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
