"""Generate project notebooks with nbformat (keeps notebooks reproducible & diffable).

Usage:
    python src/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def save(cells, name):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB_DIR / name)
    print("written", NB_DIR / name)


# ---------------------------------------------------------------- 01_eda
eda = [
    md("""
# 01 — Дані та EDA: NASA MDP `pc1` (основний) і `pc3` (розширення)

**Мета:** описати дані, виявити вади, підготувати `data/processed/*_clean.csv`.
Регресійні моделі тут **не** оцінюються (план зафіксовано у `docs/research_plan.md`).
"""),
    code("""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
TAB, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
for p in (PROC, TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160, "display.max_columns", 40)
"""),
    md("## 1. Завантаження сирих даних (read-only)"),
    code("""
pc1_raw = pd.read_csv(RAW / "pc1_raw.csv")
pc3_raw = pd.read_csv(RAW / "pc3_raw.csv")
print("pc1:", pc1_raw.shape, "| pc3:", pc3_raw.shape)
pc1_raw.head()
"""),
    md("""
## 2. Гармонізація назв змінних

`pc1` (OpenML 1068) має схему PROMISE (21 метрика), `pc3` (OpenML 1050) — розширену схему MDP (37 метрик).
Зводимо обидва до спільного набору з formula-friendly назвами (`v(g)` → `vg` тощо).
"""),
    code("""
PC1_MAP = {
    "loc": "loc", "v(g)": "vg", "ev(g)": "evg", "iv(G)": "ivg",
    "N": "n", "V": "v", "L": "l", "D": "d", "I": "i", "E": "e", "B": "b", "T": "t",
    "lOCode": "loc_code", "lOComment": "loc_comment", "lOBlank": "loc_blank",
    "locCodeAndComment": "loc_code_and_comment",
    "uniq_Op": "uniq_op", "uniq_Opnd": "uniq_opnd", "total_Op": "total_op", "total_Opnd": "total_opnd",
    "branchCount": "branch_count", "defects": "defects",
}
PC3_MAP = {
    "LOC_TOTAL": "loc", "CYCLOMATIC_COMPLEXITY": "vg", "ESSENTIAL_COMPLEXITY": "evg", "DESIGN_COMPLEXITY": "ivg",
    "HALSTEAD_LENGTH": "n", "HALSTEAD_VOLUME": "v", "HALSTEAD_LEVEL": "l", "HALSTEAD_DIFFICULTY": "d",
    "HALSTEAD_CONTENT": "i", "HALSTEAD_EFFORT": "e", "HALSTEAD_ERROR_EST": "b", "HALSTEAD_PROG_TIME": "t",
    "LOC_EXECUTABLE": "loc_code", "LOC_COMMENTS": "loc_comment", "LOC_BLANK": "loc_blank",
    "LOC_CODE_AND_COMMENT": "loc_code_and_comment",
    "NUM_UNIQUE_OPERATORS": "uniq_op", "NUM_UNIQUE_OPERANDS": "uniq_opnd",
    "NUM_OPERATORS": "total_op", "NUM_OPERANDS": "total_opnd",
    "BRANCH_COUNT": "branch_count", "c": "defects",
}
COLS = list(PC1_MAP.values())

def harmonize(df, mapping):
    out = df.rename(columns=mapping)[COLS].copy()
    out["defects"] = out["defects"].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0}).astype(int)
    return out

pc1 = harmonize(pc1_raw, PC1_MAP)
pc3 = harmonize(pc3_raw, PC3_MAP)
pc1.dtypes.value_counts(), pc3.shape
"""),
    md("## 3. Якість даних: пропуски, дублікати, неможливі значення (Shepperd et al., 2013)"),
    code("""
METRICS = [c for c in COLS if c != "defects"]

def quality(df, name):
    dup_all = df.duplicated(keep="first")
    dup_x = df.duplicated(subset=METRICS, keep=False)
    conflict = df[dup_x].groupby(METRICS)["defects"].nunique().gt(1).sum()
    return pd.Series({
        "dataset": name,
        "N": len(df),
        "missing_cells": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(dup_all.sum()),
        "conflicting_feature_groups": int(conflict),
        "non_integer_loc": int((df["loc"] % 1 != 0).sum()),
        "loc_lt_loc_code": int((df["loc"] < df["loc_code"]).sum()),
        "vg_gt_loc_plus1": int((df["vg"] > df["loc"] + 1).sum()),
        "halstead_v_zero_with_n_pos": int(((df["v"] == 0) & (df["n"] > 0)).sum()),
        "b_not_v_over_3000": int(((df["b"] - df["v"] / 3000).abs() > 0.01).sum()),
        "branch_not_2vg_minus1": int((df["branch_count"] != 2 * df["vg"] - 1).sum()),
    })

dq = pd.DataFrame([quality(pc1, "pc1"), quality(pc3, "pc3")]).set_index("dataset").T
dq.to_csv(TAB / "data_quality.csv")
dq
"""),
    md("""
**Рішення щодо очищення (зафіксовано до моделювання):**
- Сирі файли не змінюємо. Рядки **не видаляємо** в основному аналізі (як в оригіналі Menzies et al., 2007, що працювали з повними наборами) — щоб переаналіз був на тих самих даних.
- Додаємо прапорці `is_duplicate` (точний дубль попереднього рядка) і `dq_flag` (будь-яка логічна неузгодженість) → у `03_robustness` модель переоцінюється без дублікатів і без `dq_flag`.
- Додаємо log-трансформації `log_x = log(1 + x)` для ключових метрик (для log-специфікації).
"""),
    code("""
KEY = ["vg", "loc", "evg", "ivg", "b", "d", "n", "v", "e"]

def clean(df):
    out = df.copy()
    out["is_duplicate"] = out.duplicated(keep="first").astype(int)
    out["dq_flag"] = (
        (out["loc"] % 1 != 0) | (out["loc"] < out["loc_code"]) | (out["vg"] > out["loc"] + 1)
        | ((out["v"] == 0) & (out["n"] > 0))
    ).astype(int)
    for c in KEY:
        out[f"log_{c}"] = np.log1p(out[c])
    out.insert(0, "module_id", np.arange(len(out)))
    return out

pc1_clean, pc3_clean = clean(pc1), clean(pc3)
pc1_clean.to_csv(PROC / "pc1_clean.csv", index=False)
pc3_clean.to_csv(PROC / "pc3_clean.csv", index=False)
print(pc1_clean[["is_duplicate", "dq_flag"]].sum().to_dict(), pc3_clean[["is_duplicate", "dq_flag"]].sum().to_dict())
"""),
    md("## 4. Описова статистика `pc1` (`eda_summary.csv`)"),
    code("""
def summary(df, name):
    rows = []
    for c in METRICS:
        x, x0, x1 = df[c], df.loc[df.defects == 0, c], df.loc[df.defects == 1, c]
        mw = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        rows.append({
            "dataset": name, "variable": c, "N": x.count(), "mean": x.mean(), "sd": x.std(),
            "min": x.min(), "p25": x.quantile(.25), "median": x.median(), "p75": x.quantile(.75),
            "max": x.max(), "skewness": stats.skew(x), "share_zero": (x == 0).mean(),
            "median_clean": x0.median(), "median_defective": x1.median(),
            "mean_clean": x0.mean(), "mean_defective": x1.mean(),
            "mannwhitney_p": mw.pvalue,
        })
    return pd.DataFrame(rows)

eda_summary = pd.concat([summary(pc1, "pc1"), summary(pc3, "pc3")], ignore_index=True)
eda_summary.round(4).to_csv(TAB / "eda_summary.csv", index=False)
eda_summary.query("dataset == 'pc1' and variable in @KEY").set_index("variable").round(2)
"""),
    md("## 5. Частка дефектів та порівняння з оригіналом (`original_vs_us.csv`)"),
    code("""
# Menzies et al. (2007), Table 1 (N модулів і % дефектних) — [звірити зі статтею]
orig = pd.DataFrame([
    {"dataset": "pc1", "source": "Menzies et al. (2007), Table 1", "N": 1109, "defect_rate_pct": 6.94},
    {"dataset": "pc3", "source": "Menzies et al. (2007), Table 1", "N": 1563, "defect_rate_pct": 10.23},
])
ours = pd.DataFrame([
    {"dataset": k, "source": f"OpenML id={i} (this study)", "N": len(d),
     "n_defective": int(d.defects.sum()), "defect_rate_pct": round(100 * d.defects.mean(), 2),
     "n_metrics_raw": r.shape[1] - 1, "n_exact_duplicates": int(d.duplicated().sum()),
     "N_dedup": int((~d.duplicated()).sum()),
     "defect_rate_dedup_pct": round(100 * d[~d.duplicated()].defects.mean(), 2)}
    for k, i, d, r in [("pc1", 1068, pc1, pc1_raw), ("pc3", 1050, pc3, pc3_raw)]
])
original_vs_us = pd.concat([orig, ours], ignore_index=True).sort_values(["dataset", "source"])
original_vs_us["matches_original_N"] = original_vs_us.groupby("dataset")["N"].transform(lambda s: s.nunique() == 1)
original_vs_us.to_csv(TAB / "original_vs_us.csv", index=False)
original_vs_us
"""),
    md("## 6. Кореляції (`correlations.csv`) та попередній VIF"),
    code("""
corr_vars = ["defects", "vg", "loc", "evg", "ivg", "b", "d", "n", "v", "e", "branch_count"]
spear = pc1[corr_vars].corr(method="spearman")
pears = pc1[corr_vars].corr(method="pearson")
long = (spear.stack().rename("spearman").to_frame()
        .join(pears.stack().rename("pearson")).reset_index()
        .rename(columns={"level_0": "var1", "level_1": "var2"}))
long = long[long.var1 < long.var2].assign(dataset="pc1")
long_pc3 = (pc3[corr_vars].corr("spearman").stack().rename("spearman").to_frame()
            .join(pc3[corr_vars].corr("pearson").stack().rename("pearson")).reset_index()
            .rename(columns={"level_0": "var1", "level_1": "var2"}))
long_pc3 = long_pc3[long_pc3.var1 < long_pc3.var2].assign(dataset="pc3")
correlations = pd.concat([long, long_pc3]).round(4)
correlations.to_csv(TAB / "correlations.csv", index=False)
spear.round(2)
"""),
    code("""
# VIF залежить лише від X (не від defects) — допустимо до моделювання; діагностика для H2
def vif(df, cols):
    X = sm.add_constant(df[cols])
    return pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])], index=cols)

vif_tab = pd.DataFrame({
    "M2_pc1": vif(pc1, ["vg", "loc"]),
    "M3_pc1": vif(pc1, ["vg", "loc", "evg", "ivg", "b", "d"]),
    "M4_pc1": vif(pc1, ["vg", "loc", "n", "v", "e"]),
    "M3_pc3": vif(pc3, ["vg", "loc", "evg", "ivg", "b", "d"]),
}).round(2)
vif_tab.to_csv(TAB / "vif_preview.csv")
vif_tab
"""),
    md("## 7. Графіки"),
    code("""
def save_fig(fig, name):
    fig.update_layout(template="plotly_white", font=dict(size=13))
    fig.write_html(FIG / f"{name}.html", include_plotlyjs="cdn")
    try:
        fig.write_image(FIG / f"{name}.png", width=1000, height=560, scale=2)
    except Exception as exc:  # kaleido/Chrome may be unavailable
        print("PNG export skipped:", exc)
    return fig

both = pd.concat([pc1.assign(dataset="pc1"), pc3.assign(dataset="pc3")])
both["status"] = both.defects.map({0: "чистий", 1: "дефектний"})
"""),
    code("""
fig = px.histogram(pc1, x="vg", nbins=70, log_y=True,
                   title="pc1: розподіл цикломатичної складності v(G) (вісь Y — log)",
                   labels={"vg": "v(G)"})
fig.add_vline(x=10, line_dash="dash", line_color="red", annotation_text="поріг McCabe = 10")
save_fig(fig, "fig01_vg_distribution")
"""),
    code("""
fig = px.histogram(pc1, x="loc", nbins=70, log_y=True,
                   title="pc1: розподіл розміру модуля loc (вісь Y — log)", labels={"loc": "loc (рядки)"})
save_fig(fig, "fig02_loc_distribution")
"""),
    code("""
rates = both.groupby("dataset").defects.agg(["mean", "sum", "count"]).reset_index()
rates["pct"] = 100 * rates["mean"]
fig = px.bar(rates, x="dataset", y="pct", text=rates.apply(lambda r: f"{r.pct:.1f}% ({r['sum']}/{r['count']})", axis=1),
             title="Частка дефектних модулів: pc1 vs pc3", labels={"pct": "% дефектних", "dataset": ""})
fig.update_traces(textposition="outside")
fig.update_yaxes(range=[0, max(rates.pct) * 1.3])
save_fig(fig, "fig03_defect_rate")
"""),
    code("""
fig = px.box(both, x="dataset", y="vg", color="status", log_y=True, points="outliers",
             color_discrete_map={"чистий": "#4C78A8", "дефектний": "#E45756"},
             title="v(G) у дефектних vs чистих модулях (вісь Y — log)", labels={"vg": "v(G)", "dataset": ""})
save_fig(fig, "fig04_vg_boxplot_by_defects")
"""),
    code("""
# Додатково: емпірична частка дефектів за квантильними групами v(G) — візуальна перевірка форми зв'язку
pc1_bins = pc1.assign(vg_bin=pd.qcut(pc1.vg, q=5, duplicates="drop").astype(str))
g = pc1_bins.groupby("vg_bin", sort=False).agg(rate=("defects", "mean"), n=("defects", "size"),
                                               vg_med=("vg", "median")).reset_index().sort_values("vg_med")
fig = px.bar(g, x="vg_bin", y=g.rate * 100, text=g.n.map(lambda n: f"n={n}"),
             title="pc1: частка дефектів за квантильними групами v(G)",
             labels={"vg_bin": "група v(G)", "y": "% дефектних"})
save_fig(fig, "fig05_defect_rate_by_vg_bin")
"""),
    code("""
fig = px.imshow(spear, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                title="pc1: кореляції Спірмена між метриками")
save_fig(fig, "fig06_spearman_heatmap")
"""),
    md("## 8. Ключові факти для паспорта даних"),
    code("""
facts = {
    "N": len(pc1), "n_defective": int(pc1.defects.sum()), "defect_rate_pct": round(100 * pc1.defects.mean(), 2),
    "vg_median": pc1.vg.median(), "vg_mean": round(pc1.vg.mean(), 2), "vg_max": pc1.vg.max(),
    "vg_skew": round(stats.skew(pc1.vg), 2), "loc_skew": round(stats.skew(pc1["loc"]), 2),
    "share_vg_gt_10_pct": round(100 * (pc1.vg > 10).mean(), 1),
    "rate_vg_gt_10_pct": round(100 * pc1.loc[pc1.vg > 10, "defects"].mean(), 1),
    "rate_vg_le_10_pct": round(100 * pc1.loc[pc1.vg <= 10, "defects"].mean(), 1),
    "spearman_vg_loc": round(spear.loc["vg", "loc"], 3), "pearson_vg_loc": round(pears.loc["vg", "loc"], 3),
    "spearman_vg_defects": round(spear.loc["vg", "defects"], 3),
    "spearman_loc_defects": round(spear.loc["loc", "defects"], 3),
}
pd.Series(facts).to_csv(TAB / "pc1_key_facts.csv", header=["value"])
pd.Series(facts)
"""),
]

if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nb_regression import cells as reg_cells
    from nb_robustness import cells as rob_cells

    targets = {
        "01_eda.ipynb": lambda: eda,
        "02_regression.ipynb": lambda: reg_cells(md, code),
        "03_robustness.ipynb": lambda: rob_cells(md, code),
    }
    wanted = [a for a in sys.argv[1:] if a in targets] or list(targets)
    for name in wanted:
        save(targets[name](), name)
