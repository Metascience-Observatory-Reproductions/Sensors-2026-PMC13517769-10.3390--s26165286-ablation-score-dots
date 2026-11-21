# Reproducing data in "Reliability-Aware Cross-Modal Learning Behavior Sensing for Student Cognitive Bias Recognition and Teaching-Oriented Psychological Risk Warning" with a random number generator

**Summary**

- All 1500 dots of the box-and-dot plot in Figure 6 (page 26) are reproduced: both their y values (the "Performance Score") and their sideways positions, 3000 of 3000 coordinates, by one NumPy seed-42 stream.
- Recipe: `np.random.seed(42)`, then for each of the 50 boxes (10 model variants x 5 metrics) 30 draws of `np.random.normal(mean, SD)` with the mean and SD printed in Table 7, then the sideways offsets as `np.random.uniform`.
- The paper presents the dots as the "Performance distribution comparison of different MLBS-Net ablation variants" and does not say they were simulated. Its Methods describe five-fold cross-validation (five runs), not 30 runs per model.
- The Table 7 means and SDs are the generator's inputs: the plotted dots reproduce them to 3 decimals in only 11 (means) and 23 (SDs) of the 50 boxes.

## Paper

Luo Xu, Chenlu Jiang, Moxian Lin, Yan Zhan. "Reliability-Aware Cross-Modal Learning Behavior Sensing for Student Cognitive Bias Recognition and Teaching-Oriented Psychological Risk Warning". *Sensors* (Basel, Switzerland) 2026, 26, article 5286. DOI: [10.3390/s26165286](https://doi.org/10.3390/s26165286). Europe PMC: [PMC13517769](https://europepmc.org/article/PMC/PMC13517769).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 6 (page 26) is a seaborn-style box-and-dot plot: five metrics (Acc., Macro-F1, AUC, PR-AUC, Conf.) on the x axis, ten model variants in each, 30 dots per box, 1500 dots in all. The caption reads "Performance distribution comparison of different MLBS-Net ablation variants." The y axis is "Performance Score". The related Table 7 caption (Section 4.4, Ablation Study) reads "Ablation study of different components in MLBS-Net. Bold values indicate the best performance achieved among all compared methods for each evaluation metric.", and every cell is a mean ± SD, for example "0.831 ± 0.009".

What the paper says about randomness and the number of runs:

- Section 4.1.1: "Fixed random seeds were adopted to ensure the reproducibility of experimental results."
- Section 4.1.1: "Student-level grouped five-fold cross-validation was further employed, in which independent students, rather than individual records, were divided into five mutually exclusive folds." The text never says what a dot is or why a box has 30.
- Data Availability Statement: "The data presented in this study are available upon request from the corresponding author."

Nothing in the captions, Methods or data availability says the dots were simulated or generated. The paper does not say what "±" in Table 7 means.

The dots are vector graphics in the article PDF. `extract_figure_points.py` reads each dot's centre and converts it to axis units with the seven y tick marks (largest tick residual 2e-8 on the score axis); the result is `Sensors-2026-PMC13517769-10.3390--s26165286-ablation-score-dots.csv`.

## Finding

The complete program (Python, NumPy legacy generator):

```python
import numpy as np

np.random.seed(42)

# Table 7: rows = model variants (top to bottom), columns = Acc., Macro-F1, AUC, PR-AUC, Conf.
MEAN = [
    [0.831, 0.808, 0.857, 0.829, 0.842],
    [0.846, 0.821, 0.839, 0.812, 0.826],
    [0.852, 0.827, 0.861, 0.835, 0.831],
    [0.838, 0.815, 0.849, 0.821, 0.817],
    [0.844, 0.819, 0.852, 0.826, 0.829],
    [0.856, 0.832, 0.866, 0.841, 0.846],
    [0.849, 0.824, 0.858, 0.833, 0.822],
    [0.861, 0.839, 0.872, 0.847, 0.851],
    [0.854, 0.831, 0.869, 0.844, 0.849],
    [0.872, 0.855, 0.891, 0.867, 0.884],
]
SD = [
    [0.009, 0.010, 0.009, 0.011, 0.009],
    [0.008, 0.010, 0.010, 0.012, 0.010],
    [0.008, 0.009, 0.009, 0.010, 0.009],
    [0.009, 0.010, 0.010, 0.011, 0.010],
    [0.008, 0.010, 0.009, 0.011, 0.009],
    [0.008, 0.009, 0.008, 0.010, 0.008],
    [0.008, 0.009, 0.009, 0.010, 0.009],
    [0.007, 0.008, 0.008, 0.009, 0.008],
    [0.008, 0.009, 0.008, 0.010, 0.008],
    [0.006, 0.007, 0.006, 0.008, 0.006],
]

# Performance Score of the 30 dots of every box: variant by variant, metric by metric
score = {}
for v in range(10):
    for m in range(5):
        score[v, m] = np.random.normal(MEAN[v][m], SD[v][m], 30)

# sideways position of the dots (category units; box centre m - 0.36 + 0.08 v), in plotting order
xcat = {}
for m in range(5):
    for v in range(10):
        xcat[v, m] = m + (-0.36 + 0.08 * v) + np.random.uniform(-0.015, 0.015, 30)

print(score[0, 0][:3], xcat[0, 0][:3])
```

- **Scores.** Block `5 v + m` of the stream (v = variant 0-9, m = metric 0-4) is 30 `normal` draws with the Table 7 mean and SD of that cell. Dot `i` of a box is `mean + SD z[i]` in the order the PDF draws the dots. For example, the dots of "Full MLBS-Net", Acc. are `0.872 + 0.006 z` with draws 1350-1379.
- **Sideways positions.** Immediately after the 1500 normal draws, 1500 `uniform(-0.015, 0.015)` draws give each dot's offset from its box centre, in plotting order (metric by metric, variant inside it). With 1 category = 59.62 pt, the box centre of variant `v` of metric `m` is `m - 0.36 + 0.08 v`. The widths 0.08 and 0.03 and the offset 0.36 are read from the figure; they are round in category units.
- **Derived values.** None. The plotted box edges and medians are the quartiles and median of these 1500 values (check 6).
- **Precision.** The published value is a PDF coordinate, stored to about 0.0001 pt. A dot counts as reproduced when it is within 0.01 pt of the generated value, in y and in x. The largest difference is 0.00028 pt (2.3e-7 score units).
- The paper does not say the values were simulated.

Run `python replay.py`. It writes `compare.csv` and prints, as its last line:

`3000 of 3000 plotted coordinates reproduced (1500 of 1500 y values from np.random.normal, 1500 of 1500 x positions from np.random.uniform; seed 42, tolerance 0.01 pt)`

## Published vs generated values

First three and last dots of two boxes; the 1500 rows are in `compare.csv` (y values to 7 decimals, x to 4).

<table>
<tr><th rowspan="2">Metric</th><th rowspan="2">Model variant</th><th rowspan="2">Dot</th><th colspan="3">Performance Score (y axis)</th><th colspan="3">Horizontal position (pt on page 26)</th></tr>
<tr><th>normal draw</th><th>published</th><th>generated</th><th>uniform draw</th><th>published</th><th>generated</th></tr>
<tr><td>Acc.</td><td>w/o Textual Encoding</td><td>1</td><td>0</td><td>0.835470</td><td>0.835470</td><td>0</td><td>196.560</td><td>196.560</td></tr>
<tr><td>Acc.</td><td>w/o Textual Encoding</td><td>2</td><td>1</td><td>0.829756</td><td>0.829756</td><td>1</td><td>197.553</td><td>197.553</td></tr>
<tr><td>Acc.</td><td>w/o Textual Encoding</td><td>3</td><td>2</td><td>0.836829</td><td>0.836829</td><td>2</td><td>196.969</td><td>196.969</td></tr>
<tr><td>Acc.</td><td>w/o Textual Encoding</td><td>30</td><td>29</td><td>0.828375</td><td>0.828375</td><td>29</td><td>197.129</td><td>197.129</td></tr>
<tr><td>Conf.</td><td>Full MLBS-Net</td><td>1</td><td>1470</td><td>0.891180</td><td>0.891180</td><td>1470</td><td>479.019</td><td>479.019</td></tr>
<tr><td>Conf.</td><td>Full MLBS-Net</td><td>2</td><td>1471</td><td>0.880341</td><td>0.880341</td><td>1471</td><td>479.268</td><td>479.268</td></tr>
<tr><td>Conf.</td><td>Full MLBS-Net</td><td>3</td><td>1472</td><td>0.883196</td><td>0.883196</td><td>1472</td><td>477.916</td><td>477.916</td></tr>
<tr><td>Conf.</td><td>Full MLBS-Net</td><td>30</td><td>1499</td><td>0.887555</td><td>0.887555</td><td>1499</td><td>478.180</td><td>478.180</td></tr>
</table>

## Figure overlays

Red ring: a published point the generator reproduces; black `+`: the generated value (at the point's own x position); grey ring: a published point that is not reproduced (none). The right panel's labels give the draws and constants of the first box of each metric.

![Figure 6: 1500 of 1500 points reproduced](overlays/figure_6_overlay.png)

Figure 6 of Xu et al. 2026 (CC BY 4.0), with markers added.

![Figure 6 close-up: Full MLBS-Net, Acc.](overlays/figure_6_zoom_full_mlbs_net_acc.png)

Figure 6 of Xu et al. 2026 (CC BY 4.0), with markers added (close-up of one box).

## Supporting observations (`python checks.py`)

1. The figure holds 1500 dots in 50 boxes, 30 per box.
2. Taken as per-run results, the dots should reproduce Table 7. They do not: the mean of a box's 30 dots equals the Table 7 mean at 3 decimals in 11 of 50 boxes, the SD equals the Table 7 SD in 23 of 50, and both in 7 of 50 (dot mean minus table mean from -0.0034 to +0.0033). Standardised with the Table 7 values, the 1500 dots have mean +0.049 and SD 0.990, as 1500 normal draws do.
3. Of seeds 0-99999, only seed 42 reproduces the first box.
4. The loop order matters: a metric-major order reproduces 2 of 50 boxes (ties between cells with equal mean and SD), the variant-major order 50 of 50.
5. Five-fold cross-validation gives 5 runs; each box has 30 dots.
6. The drawn medians and box edges (50 boxes) equal the median and quartiles of the dots within 0.0002 pt, so the box plot was drawn from these 1500 values.
7. The "MLBS-Net" row of Tables 5 and 6 equals the "Full MLBS-Net" row of Table 7 for Acc., Macro-F1, AUC and PR-AUC. For Conf., Table 5 gives 0.889 ± 0.006 while Tables 6 and 7 give 0.884 ± 0.006.
8. The Section 4.4 text "0.831 ± 0.009 and 0.808 ± 0.010" equals the first row of Table 7.

## Not explained

- How the Table 7 means and SDs themselves were obtained. They are inputs of the reproduced stream; the dots do not reproduce them (check 2).
- The Table 5 / Table 6 / Table 7 difference in Conf. for MLBS-Net (check 7).
- Tables 5 and 6 (other methods) and Figure 4 (bars, page 23) were not tested against any generator beyond the screen's own pass over the PDF, which flagged only page 26. Figure 5's ROC curves (page 25) are smooth curves without visible sampling noise; no stochastic component was tested.
- Possible neutral explanations: the figure may illustrate the tabulated mean ± SD rather than show per-run scores, or the plotting script may have produced placeholder data.

## Open checks

- Ask what a dot represents and why there are 30 per box when five folds are described.
- Compare with the per-fold results and code, if the authors provide them ("available upon request").

## Technical notes

- The "Generator details" table below, written automatically, counts "0 of 28" and similar for every block and lists maps such as `658.33 + -9.386 * z`. Those are in raw PDF page y coordinates (pt, y pointing down) with a tolerance of 1e-8, finer than the 32-bit storage of a coordinate, so it counts nothing as reproduced. In axis units, with the Table 7 means and SDs as constants, the same blocks reproduce to 2.3e-7 score units; `-9.386 pt` is `0.009 x 1043 pt per unit`, and the kit's 50 blocks are the 50 boxes (kit block F1B1 = draws 0-29, F1B11 = draws 30-59, and so on).
- `np.random.normal(mean, SD, 30)` in the legacy generator is `mean + SD * standard_normal(30)`, which draws 15 Gaussian pairs from the stream with none carried over, so the 1500 normal draws end on a pair boundary and the `uniform` draws that follow continue the same generator state.
- The score axis is calibrated from its seven tick marks (0.78 to 0.90, 20.859 pt apart); the sideways axis uses the five metric tick marks (59.62 pt apart).

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC / PMC Open Access PDF-figure screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Related reproductions

The last author, Yan Zhan (China Agricultural University and Peking University affiliations), is shared with four other *Sensors* 2026 papers that also have a reproduction repository, each for dots plotted in a figure:

- [Sensors-2026-PMC12846129-10.3390--s26020737-tumor-grading-violin-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC12846129-10.3390--s26020737-tumor-grading-violin-dots): Xie L, Xiao S, Ming B, Xiang Z, Rui Z, Liu X, Zhan Y. "A Sensor-Oriented Multimodal Medical Data Acquisition and Modeling Framework for Tumor Grading and Treatment Response Analysis". *Sensors* 2026. Shared author: Y. Zhan.
- [Sensors-2026-PMC13165537-10.3390--s26092791-wind-rmse-plotted-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13165537-10.3390--s26092791-wind-rmse-plotted-dots): Zhang S, Liu Z, Sun K, Wang Y, Hu X, Zhang Z, Zhan Y. "Artificial Intelligence-Driven Sensing Framework with Multimodal Sensor Importance Learning for Smart Energy Systems". *Sensors* 2026. Shared author: Y. Zhan.
- [Sensors-2026-PMC13363717-10.3390--s26134234-figure4-regression-scatter](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13363717-10.3390--s26134234-figure4-regression-scatter): Li Y, Zhao J, Wei Y, Wang X, Yang Y, Yang Y, Zhan Y. "A Multisource Hardware Sensing Signal Fusion Network for Robust State Prediction and Anomaly Perception". *Sensors* 2026. Shared author: Y. Zhan.
- [Sensors-2026-PMC13074702-10.3390--s26072072-ablation-mae-boxplot-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13074702-10.3390--s26072072-ablation-mae-boxplot-dots): Sun S, Chen M, Mo M, Yan X, Xiong Z, Hu Y, Zhan Y. "An Uncertainty-Aware Temporal Transformer for Probabilistic Interval Modeling in Wind Power Forecasting". *Sensors* 2026. Shared author: Y. Zhan. Its figure is also an ablation box-and-dot plot.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `658.3312682008295 + -9.386358919615777 * np.random.standard_normal(30)` | — | 0–29 | 0 of 28 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `642.6874203344752 + -8.343430666451882 * np.random.standard_normal(180)` | — | 150–179 | 0 of 29 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `636.4298207326894 + -8.343440967120037 * np.random.standard_normal(330)` | — | 300–329 | 0 of 29 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `651.0308551597407 + -9.386357748504874 * np.random.standard_normal(480)` | — | 450–479 | 0 of 30 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `644.7732439670357 + -8.343426511630701 * np.random.standard_normal(630)` | — | 600–629 | 0 of 30 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `632.2580723997007 + -8.343425736266381 * np.random.standard_normal(780)` | — | 750–779 | 0 of 28 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `639.5587224980718 + -8.343437941843819 * np.random.standard_normal(930)` | — | 900–929 | 0 of 28 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `627.0434697642227 + -7.300485756369736 * np.random.standard_normal(1080)` | — | 1050–1079 | 0 of 28 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `634.344009270355 + -8.343413963609539 * np.random.standard_normal(1230)` | — | 1200–1229 | 0 of 28 |
| F1B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `615.5713155424755 + -6.257561374672913 * np.random.standard_normal(1380)` | — | 1350–1379 | 0 of 30 |
| F1B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `682.3186131333316 + -10.429275668361559 * np.random.standard_normal(60)` | — | 30–59 | 0 of 29 |
| F1B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `668.7606227449307 + -10.42928478461963 * np.random.standard_normal(210)` | — | 180–209 | 0 of 28 |
| F1B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `662.5030834027609 + -9.386332716079066 * np.random.standard_normal(360)` | — | 330–359 | 0 of 29 |
| F1B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `675.0182908793948 + -10.429276957437569 * np.random.standard_normal(510)` | — | 480–509 | 0 of 28 |
| F1B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `670.846525082772 + -10.429274137076643 * np.random.standard_normal(660)` | — | 630–659 | 0 of 28 |
| F1B16 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `657.2884663863139 + -9.386346746004543 * np.random.standard_normal(810)` | — | 780–809 | 0 of 30 |
| F1B17 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `665.6317593963279 + -9.386372998471224 * np.random.standard_normal(960)` | — | 930–959 | 0 of 29 |
| F1B18 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `649.9880164523967 + -8.343426172324165 * np.random.standard_normal(1110)` | — | 1080–1109 | 0 of 29 |
| F1B19 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `658.3312939771577 + -9.38634568162016 * np.random.standard_normal(1260)` | — | 1230–1259 | 0 of 29 |
| F1B20 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `633.3010911558879 + -7.300491285085963 * np.random.standard_normal(1410)` | — | 1380–1409 | 0 of 29 |
| F1B21 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `631.2152153772514 + -9.386358655708307 * np.random.standard_normal(90)` | — | 60–89 | 0 of 28 |
| F1B22 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `649.9878825751538 + -10.42928849028236 * np.random.standard_normal(240)` | — | 210–239 | 0 of 29 |
| F1B23 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `627.043585847939 + -9.386363647286485 * np.random.standard_normal(390)` | — | 360–389 | 0 of 29 |
| F1B24 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `639.5585961614862 + -10.429289845043755 * np.random.standard_normal(540)` | — | 510–539 | 0 of 29 |
| F1B25 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `636.4299000328655 + -9.3863433616317 * np.random.standard_normal(690)` | — | 660–689 | 0 of 28 |
| F1B26 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `621.8288096454546 + -8.343436669996644 * np.random.standard_normal(840)` | — | 810–839 | 0 of 30 |
| F1B27 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `630.1722477719962 + -9.386349853197505 * np.random.standard_normal(990)` | — | 960–989 | 0 of 28 |
| F1B28 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `615.5712424465773 + -8.343424200614026 * np.random.standard_normal(1140)` | — | 1110–1139 | 0 of 28 |
| F1B29 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `618.7001426307901 + -8.34342191038368 * np.random.standard_normal(1290)` | — | 1260–1289 | 0 of 29 |
| F1B30 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `595.7556763836172 + -6.257573183356673 * np.random.standard_normal(1440)` | — | 1410–1439 | 0 of 30 |
| F1B31 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `660.4172011990385 + -11.472192794380888 * np.random.standard_normal(120)` | — | 90–119 | 0 of 30 |
| F1B32 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `678.1469782023986 + -12.515129483806025 * np.random.standard_normal(270)` | — | 240–269 | 0 of 29 |
| F1B33 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `654.1595454135705 + -10.429279511379614 * np.random.standard_normal(420)` | — | 390–419 | 1 of 29 |
| F1B34 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `668.7606434043191 + -11.47221884844771 * np.random.standard_normal(570)` | — | 540–569 | 0 of 28 |
| F1B35 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `663.54590998472 + -11.472203750588283 * np.random.standard_normal(720)` | — | 690–719 | 1 of 29 |
| F1B36 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `647.9020503797902 + -10.429292009502392 * np.random.standard_normal(870)` | — | 840–869 | 0 of 28 |
| F1B37 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `656.2454941754703 + -10.429274421050122 * np.random.standard_normal(1020)` | — | 990–1019 | 0 of 28 |
| F1B38 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `641.6444782984026 + -9.386346933176243 * np.random.standard_normal(1170)` | — | 1140–1169 | 1 of 29 |
| F1B39 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `644.7732989195392 + -10.42927916476044 * np.random.standard_normal(1320)` | — | 1290–1319 | 0 of 28 |
| F1B40 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517769.1/PMC13517769.1.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `620.7860314385858 + -8.343428629948397 * np.random.standard_normal(1470)` | — | 1440–1469 | 0 of 29 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Sensors-2026-PMC13517769-10.3390--s26165286-ablation-score-dots.csv` | the 1500 plotted dots read from the PDF (PDF x, y in pt, and the value on the y axis) |
| `axes.csv` | y and x tick positions used for the axis calibration |
| `table5.csv`, `table6.csv`, `table7.csv` | Tables 5-7 transcribed from the article XML (mean and SD columns) |
| `transcribe_tables.py` | writes the three table CSVs from `sources/` |
| `extract_figure_points.py` | reads the dots and ticks of Figure 6 from `sources/10.3390--s26165286.pdf` |
| `replay.py` | regenerates every dot with NumPy and writes `compare.csv`; exits non-zero on any mismatch |
| `compare.csv` | published, generated and difference for every dot, y and x |
| `checks.py` | the supporting observations above |
| `make_overlays.py`, `overlays/` | the overlay figures |
| `requirements.txt` | numpy, pymupdf, matplotlib |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research received no external funding."
