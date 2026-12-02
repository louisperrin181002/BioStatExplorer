# BioStat Explorer

Desktop app for plate-reader and other lab data: import, filter, plot with
significance stars, statistics, and publication exports.

## Run

```
pip install -r requirements.txt
python run.py
```

Build the Mac app: `pyinstaller --noconfirm BioStatExplorer.spec`
(Windows: the GitHub Actions workflow builds an .exe on every push to main).

## Getting data in

* **Open Data** (⌘O) — Excel (.xlsx), CSV/TSV. One row per sample, one
  column per measurement or label. Merged cells (e.g. *Experiment* written
  once over its replicate rows) are filled into every row; instrument
  preambles above the table are skipped; numbers stored as text are
  converted. Several files are stacked, with a *Source File* column.
* **Import Plate** (⇧⌘I) — plate-reader exports (e.g. BMG CLARIOstar).
  Every 8 × 12 (or other) grid in the sheet is found — GFP, mKate, OD, raw
  and normalised — and named from its wavelengths. Wells at the detector
  maximum (saturation) and overflow cells are flagged. Add a plate map
  (strain / medium per well: type, paste from Excel or import it), then
  **Build Dataset From Plate**.

## Projects and undo

**File → Save Project** (⌘S) keeps everything in one `.bse` file: the data,
every graph setting (colours, order, labels, filters, test), the plate
grids and plate series, the curve settings and the figure layout. **Open
Project** (⇧⌘O) brings it back exactly. **Edit → Undo / Redo** (⌘Z / ⇧⌘Z)
for data changes, colours, order, labels and layout. Closing with unsaved
changes asks to save.

## Plates: corrections and series

* **Corrections** (Plate tab): subtract blanks — the wells labelled
  `blank` (or any label, several separated by commas) in a plate-map
  layer, optionally matched by medium so each well gets its own medium's
  blank — and divide every readout by OD. Raw values are kept as
  `… (raw)`; blank wells are dropped.
* **Plate series**: select several export files in Import Plate (e.g. 8 h,
  16 h, 24 h). The time is read from the file names (`16h`, `30 min`,
  `3 days`; editable), one plate map applies to all, and the dataset gets
  `Plate` and `Time (h)` columns. Import the OD files of the same time
  points afterwards: they are added to the same plates. Corrections are
  applied plate by plate.

## Graph types

Bar, box, violin, beeswarm, box + swarm, **raincloud**, **dot plot**,
scatter, **bubble chart**, line, growth curve, **density (overlaid)**,
**ridge plot**, stacked bar, stacked histogram, heatmap, volcano,
dendrogram, correlation network, **PCA (scores)**, **PCA (scree)**,
**Venn diagram**, **UpSet plot**, and the two model-vs-measured charts. Significance brackets are drawn on
bar, box, violin, beeswarm, box + swarm and raincloud.

A few need a column that the others do not:

* **Bubble chart** takes a *Bubble size* column — a third measurement,
  drawn as the **area** of each point (not the radius, which would
  exaggerate large values about fourfold). The key shows three real
  values from the data at their drawn size.
* **Venn diagram** and **UpSet plot** read the **X groups as the sets**
  and **Color by as what is in them** (a gene, a construct, a strain).
  Venn draws two or three sets with exact counts; UpSet handles any
  number, one column per exact combination — so the columns add up to
  the total, which the overlapping regions of a Venn do not.
* **Ridge plot** scales every curve to the same height, so heights are
  not comparable between rows; positions and widths are.
* **Dot plot** is not anchored at zero, which is why it suits fold
  changes and normalised values that bars would misrepresent.
* **PCA** takes a **Features** list instead of a single Metric — see
  below.

### PCA

One point per row, placed by all the chosen measurements at once and
coloured by X (or Color by). What to look for is whether replicates of a
condition land together, and which conditions separate.

* **Features** picks the measurements the components are built from.
  Columns whose name says they *index* a reading rather than being one —
  `replicate`, `well`, `row`, `column`, `plate`, `cycle` — start
  **unticked**, because a replicate number carried in as if it were a
  measurement adds a whole axis of nothing, and it is the easiest way to
  get a PCA quietly wrong. They are unticked, not hidden: tick one back
  if you mean it. A tick you change is kept when filters change.
* Everything is **z-scored** before the decomposition, so a fluorescence
  channel reading in the thousands does not outvote an OD600 near 0.5
  purely because of its units.
* **Loading arrows** are the measurements. Arrows pointing the same way
  move together; a point far along an arrow is high in that measurement.
* **Components** chooses which two go on the axes — the separation of
  interest is not always in the first two. Asking for a component that
  does not exist falls back to PC1 vs PC2 and says so on the plot.
* **95% ellipses** are drawn per group where a group has at least three
  points.
* Rows with a gap in any chosen measurement are **left out** (a PCA
  cannot place an incomplete row), and **constant columns** are dropped.
  Both counts are stated on the plot rather than applied silently.
* **PCA (scree)** is the check on the score plot: if PC1 and PC2 between
  them hold little of the variance, a tidy-looking score plot is not
  saying much. It marks how many components reach 80%.

The component scores match scikit-learn's `PCA` to within 1e-9, which
the self-test asserts; the signs are fixed deterministically so that
re-drawing after a filter change cannot flip the plot and look like the
result moved.

## Clicking a point

Click any data point to have it named: the label gives the row's
identifier and its values, straight from the sheet. It works the same on
a volcano point, a bubble, a dot in a swarm or a raincloud, a scatter
point, a **PCA score** (whose label adds its component scores) and a
point on the model-vs-measured chart. On a line or growth
curve the markers are means, and the label says so — it gives the mean,
the error and the number of replicates behind it rather than pretending
to show one reading. Click anywhere else to take the label away.

Clicking the **title**, an **axis label** or a **group name** still edits
or recolours it as before; where the two overlap, the editable text wins.

## Curves

Curve fitting lives on the **Plotting Dashboard** — chart type *Growth
curve (mean ± error)* — rather than in a tab of its own, so a fitted
curve is built with the same controls as any other figure. It fits, per
well or per group: a logistic growth curve (K, growth rate r, doubling
time, lag time, time of fastest growth), the model-free maximum growth
rate (steepest slope of ln OD), or a dose-response curve (4PL: EC50 with
95% CI, Hill slope, bottom, top). **Compare Parameters on the Plotting
Dashboard** turns the table into the dataset, e.g. growth rate by strain
with statistics (Undo returns to the data).

How the error is drawn is set in the Style tab: **Error bars**
(SD / SEM / 95% CI), **Shown as** (band, bars or mean only), **Error
around** (the fitted curve or the mean — the band is clamped to enclose
whichever is chosen) and **Draw the error as smooth curves**, which
draws the band on the fitted curve's own grid so its edges follow the
curve instead of cutting between timepoints. Only the drawing changes:
the error is always the replicate spread, interpolated between
timepoints with a monotone cubic that cannot overshoot.

## Figure layout

**＋ Add to Layout** (above the graph) puts the current graph on the
**Layout** page: journal width (85 / 120 / 174 / 190 mm), columns, panel
height, one font size, panel letters. Each panel keeps its own data, so
graphs from different datasets share a page. Export PDF / SVG / PNG / TIFF.

## FlowPy statistics

Open a FlowPy *Export Data* table (CSV or Excel) like any other file: one
row per sample with columns such as `Lymph / CD3+ | CD3 FITC-A Median`; X
defaults to your Group column. Long tables (one row per sample ×
population) show one population at a time (*Show only › Population*).

## Statistics

Both the **Statistical Analysis** report and the stars on plots come from
the same engine (`src/statistics_engine.py`), so they always agree.

| Data | Test | Comparisons |
|---|---|---|
| 2 groups | Student's t, Welch's t, Mann-Whitney U | — |
| > 2 groups, normal | one-way ANOVA | Tukey HSD (all pairs) or Dunnett (vs a reference group) |
| > 2 groups, unequal variances | Welch ANOVA | Games-Howell |
| > 2 groups, not normal | Kruskal-Wallis | Dunn's, Bonferroni over the comparisons made |
| paired, 2 groups | paired t, Wilcoxon signed-rank | — |
| paired, > 2 groups | repeated-measures ANOVA, Friedman | paired tests, Holm-corrected |
| two factors (X × Color by) | two-way ANOVA (type II), partial eta² | within each X group, pooled error, Šídák |

A two-group test chosen for more than two groups runs on each pair,
Holm-corrected. With a **Group / Color By** column, colours are compared
within each X group, and p-values are also Holm-corrected across X groups.
Reported for each comparison: adjusted and unadjusted p, the difference
with its 95% CI (where the test gives one) and an effect size (Cohen's d
and Hedges' g, rank-biserial r, Cohen's dz; eta² / epsilon² for omnibus
tests). Stars: ns p ≥ 0.05, * < 0.05, ** < 0.01, *** < 0.001,
**** < 0.0001; all tests two-sided.

**Outliers**: Grubbs' test (alpha 0.05) within each group; flagged values
are listed in the report, and *Leave out outliers* excludes them from the
test and the plot.

**Auto** checks normality (Shapiro-Wilk, per group, n ≥ 3) and equal
variances (Brown-Forsythe, n ≥ 3) and picks the test from the table. With
fewer values it assumes normality and says so. These checks have little
power with few replicates, so if you know your data's distribution, choose
the test yourself.

Example methods text (adapt to your choices):

> Groups were compared by one-way ANOVA followed by Dunnett's multiple
> comparisons test against the wild type (BioStat Explorer, using SciPy
> and statsmodels). Data are mean ± SEM of n biological replicates;
> p < 0.05 was considered significant.

The engine is checked against SciPy, statsmodels, pingouin and
scikit-posthocs: `pip install -r requirements-dev.txt` then
`python tests/test_statistics.py`.

## Exports

* Figure: PNG / TIFF (600 dpi), SVG and PDF with editable text (Inkscape,
  Illustrator).
* Statistics (Excel): group summary, every comparison as a table, and the
  full report. PDF report (A4) with the figure, summary and report.
* Data table (CSV) of the rows currently shown.
