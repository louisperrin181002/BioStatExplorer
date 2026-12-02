"""Drive the real window with PCA selected, without a screen."""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np, pandas as pd
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
import run as app_mod
from src.plotting import PlottingEngine as PE

fails = []
def check(label, ok, detail=""):
    print(("  \033[32mPASS\033[0m  " if ok else "  \033[31mFAIL\033[0m  ") + label
          + ("" if ok else "  — " + str(detail)))
    if not ok: fails.append(label)

app = QApplication(sys.argv[:1])
w = app_mod.BioStatExplorer() if hasattr(app_mod, "BioStatExplorer") else None
if w is None:
    cands = [n for n in dir(app_mod) if n.endswith("Window") or "Explorer" in n]
    print("main window class candidates:", cands); sys.exit(2)

rng = np.random.default_rng(5); rows = []
for cond, b in (("WT",(1.0,1.0)), ("Off",(2.6,1.2)), ("On",(2.5,3.1))):
    for rep in range(6):
        rows.append({"Condition": cond, "Replicate": rep+1,
                     "GFP": b[0]*1000+rng.normal(0,80),
                     "mKate": b[1]*700+rng.normal(0,55),
                     "OD600": 0.42+rng.normal(0,0.02)})
df = pd.DataFrame(rows)

w._building = True
w.master_df = df.copy()
w.filtered_df = df.copy()
w.metric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
w.metadata_cols = [c for c in df.columns if c not in w.metric_cols]
w._building = False
w.update_selectors(choose_defaults=True)

check("window builds with data", w.filtered_df is not None and len(w.filtered_df) == 18)

w.chart_selector.setCurrentText(PE.PCA_SCORES)
w._sync_control_visibility()
check("PCA appears in the chart menu",
      w.chart_selector.currentText() == PE.PCA_SCORES)
check("the Features box is shown for PCA", not w.pca_feature_list.isHidden())
check("the component spins are shown", not w._pc_axes_widget.isHidden())
check("help text is set", bool(w.chart_help_label.text()))

names = [w.pca_feature_list.item(i).text() for i in range(w.pca_feature_list.count())]
ticked = [w.pca_feature_list.item(i).text() for i in range(w.pca_feature_list.count())
          if w.pca_feature_list.item(i).checkState() == Qt.CheckState.Checked]
check(f"features listed {names}", set(names) >= {"GFP","mKate","OD600","Replicate"}, names)
check(f"Replicate starts unticked, measurements ticked {ticked}",
      "Replicate" not in ticked and {"GFP","mKate","OD600"} <= set(ticked), ticked)
check("get_pca_features returns the ticked ones",
      set(w.get_pca_features()) == set(ticked))

w.update_plot()
ax = w.ax
check("the score plot drew points", len(ax.collections) >= 3, len(ax.collections))
check("axis labels carry the variance share",
      "% of variance" in ax.get_xlabel(), ax.get_xlabel())
pts = getattr(ax, "_bse_points", None)
check("points are clickable (inspector registered)",
      pts is not None and len(pts["x"]) == 18, None if pts is None else len(pts["x"]))
check("component scores are in the click fields",
      pts is not None and any("PC1 score" == f for f in pts["fields"]),
      None if pts is None else pts["fields"])

# unticking a feature must change the result
before = ax.get_xlabel()
for i in range(w.pca_feature_list.count()):
    it = w.pca_feature_list.item(i)
    if it.text() == "OD600": it.setCheckState(Qt.CheckState.Unchecked)
w.update_plot()
check("unticking a feature redraws with a different decomposition",
      w.ax.get_xlabel() != before, f"{before} -> {w.ax.get_xlabel()}")
for i in range(w.pca_feature_list.count()):
    it = w.pca_feature_list.item(i)
    if it.text() == "OD600": it.setCheckState(Qt.CheckState.Checked)

# "show all metrics" must not draw the same PCA four times
w.show_all_metrics_cb.setChecked(True)
w.update_plot()
check("'show all metrics' still draws one PCA, not one per metric",
      len(w.axes) == 1, len(w.axes))
w.show_all_metrics_cb.setChecked(False)

w.chart_selector.setCurrentText(PE.PCA_SCREE)
w._sync_control_visibility(); w.update_plot()
check("the scree draws", len(w.ax.patches) >= 3, len(w.ax.patches))
check("component spins hidden on the scree",
      w._pc_axes_widget.isHidden())
check("the Features box stays shown on the scree",
      not w.pca_feature_list.isHidden())

# saving and restoring a project must keep the PCA settings
w.chart_selector.setCurrentText(PE.PCA_SCORES)
w.pc_y_spin.setValue(3); w.pca_ellipses_cb.setChecked(True)
spec = w.plot_spec()
check("spec records the PCA settings",
      spec["pc_y"] == 3 and spec["pca_ellipses"] and spec["pca_features"],
      {k: spec[k] for k in ("pc_x","pc_y","pca_ellipses","pca_features")})
w.pc_y_spin.setValue(2); w.pca_ellipses_cb.setChecked(False)
w._apply_spec(spec)
check("restoring a saved figure brings them back",
      w.pc_y_spin.value() == 3 and w.pca_ellipses_cb.isChecked(),
      f"pc_y={w.pc_y_spin.value()} ell={w.pca_ellipses_cb.isChecked()}")

# a non-PCA chart must hide all of it again
w.chart_selector.setCurrentText("Box + Swarm")
w._sync_control_visibility()
check("PCA controls hidden on other charts",
      w.pca_feature_list.isHidden() and w._pc_axes_widget.isHidden())
w.update_plot()
check("other charts still draw after PCA", len(w.axes) >= 1)

print()
if fails:
    print(f"\033[31m{len(fails)} FAILED\033[0m"); [print("  -", f) for f in fails]; sys.exit(1)
print("\033[32mall PCA GUI checks passed\033[0m")
