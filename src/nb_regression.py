"""Cells for notebooks/02_regression.ipynb."""


def cells(md, code):
    return [
        md("""
# 02 — Основний регресійний аналіз: LPM (OLS + HC3) на NASA `pc1`

Реалізує Етап 6 з `docs/research_plan.md`. Специфікації зафіксовано **до** запуску:

| Модель | Формула |
|---|---|
| M1 | `defects ~ vg` |
| M2 | `defects ~ vg + loc` |
| **M3 (основна)** | `defects ~ vg + loc + evg + ivg + b + d` |
| M4 (тест H2) | `defects ~ vg + loc + n + v + e` |

**Критерій успіху (Етап 3А):** $\\beta_{v(G)} > 0$ у M3 і 95% ДІ (HC3) не перетинає 0.
"""),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src" if Path.cwd().name == "notebooks" else Path.cwd() / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             brier_score_loss, confusion_matrix)

from analysis_utils import (RANDOM_STATE, PROC, TAB, FIG, SPEC, M3_VARS, ALL_METRICS,
                            fit_lpm, tidy, vif_table, stars, style_fig)

np.random.seed(RANDOM_STATE)
pd.set_option("display.width", 180, "display.max_columns", 30, "display.float_format", "{:.4f}".format)
df = pd.read_csv(PROC / "pc1_clean.csv")
print(df.shape, "| defect rate:", round(df.defects.mean(), 4))
"""),
        md("""
## 1. Перевірка назв колонок і детермінованих залежностей

Назви в `pc1_clean.csv` гармонізовано: `v(G)` → `vg`, `ev(G)` → `evg`, `iv(G)` → `ivg`, Холстед: `n, v, l, d, i, e, b, t`.
Перед моделюванням перевіряємо «ідеально колінеарні дублікати», яких треба уникати.
"""),
        code("""
needed = set(M3_VARS) | {"n", "v", "e", "branch_count", "defects"}
assert needed <= set(df.columns), needed - set(df.columns)

checks = pd.Series({
    "corr(b, v)  [b = V/3000]": df["b"].corr(df["v"]),
    "corr(branch_count, vg)  [≈ 2·v(G) − 1]": df["branch_count"].corr(df["vg"]),
    "share rows branch_count == 2·vg − 1": (df["branch_count"] == 2 * df["vg"] - 1).mean(),
    "corr(n, v)": df["n"].corr(df["v"]),
    "corr(t, e)  [t = E/18]": df["t"].corr(df["e"]),
    "corr(loc, loc_code)": df["loc"].corr(df["loc_code"]),
})
checks.round(4)
"""),
        md("""
**Висновок:** `branch_count` (≈ 2·v(G) − 1), `t` (= E/18) та пара `b`/`v` разом — майже ідеальні дублікати.
Тому в M3 використовуємо `b` (оцінка помилок, ∝ обсягу) і `d` (difficulty — найменш скорельована з розміром метрика Холстеда), без `v`, `t`, `branch_count`.
"""),
        md("## 2. Оцінювання моделей M1–M4 (OLS, HC3)"),
        code("""
results = {name: fit_lpm(f, df) for name, f in SPEC.items()}
main_table = pd.concat([tidy(r, n) for n, r in results.items()], ignore_index=True)

wide = main_table.assign(cell=main_table.apply(
    lambda r: f"{r.coef:.4g}{stars(r.p_value)} [{r.ci_low:.3g}; {r.ci_high:.3g}]", axis=1))
wide = wide.pivot(index="variable", columns="model", values="cell").reindex(
    ["Intercept", "vg", "loc", "evg", "ivg", "b", "d", "n", "v", "e"]).fillna("")
fit_rows = pd.DataFrame({n: {"N": int(r.nobs), "R2": f"{r.rsquared:.4f}", "Adj. R2": f"{r.rsquared_adj:.4f}"}
                         for n, r in results.items()})
pd.concat([wide, fit_rows])
"""),
        code("""
# Основна таблиця для Моделей 1–3 (вимога) + M4 як заздалегідь запланований тест H2
main_table.to_csv(TAB / "regression_main_table.csv", index=False)
main_table.query("variable == 'vg'")[["model", "coef", "coef_pp", "coef_pp_per_sd", "se_hc3",
                                      "ci_low", "ci_high", "p_value", "N", "r2", "adj_r2"]]
"""),
        code("""
m3 = results["M3"]
b1, (lo, hi), p = m3.params["vg"], m3.conf_int().loc["vg"], m3.pvalues["vg"]
success = (b1 > 0) and (lo > 0)
print(f"M3: β(v(G)) = {b1:.5f} ({100*b1:.3f} п.п. на +1 v(G)), 95% ДІ [{lo:.5f}; {hi:.5f}], p = {p:.4f}")
print("КРИТЕРІЙ УСПІХУ (Етап 3А):", "ПІДТВЕРДЖЕНО" if success else "НЕ ПІДТВЕРДЖЕНО")
"""),
        md("### Як змінюється коефіцієнт `v(G)` між моделями"),
        code("""
vg_rows = main_table.query("variable == 'vg'")
fig = go.Figure(go.Scatter(
    x=vg_rows.coef_pp, y=vg_rows.model, mode="markers", marker=dict(size=12),
    error_x=dict(type="data", symmetric=False,
                 array=(vg_rows.ci_high - vg_rows.coef) * 100, arrayminus=(vg_rows.coef - vg_rows.ci_low) * 100)))
fig.add_vline(x=0, line_dash="dash", line_color="red")
fig.update_layout(title="Коефіцієнт v(G) у M1–M4 (п.п. на +1 одиницю, 95% ДІ HC3)",
                  xaxis_title="Δ ймовірності дефекту, п.п.", yaxis=dict(autorange="reversed"))
style_fig(fig, "fig07_vg_coef_across_models", height=420)
"""),
        md("## 3. Діагностика: VIF, гетероскедастичність, залишки, впливові спостереження"),
        code("""
vif_rows = []
for name, cols in {"M2": ["vg", "loc"], "M3": M3_VARS, "M4_H2": ["vg", "loc", "n", "v", "e"]}.items():
    v = vif_table(df, cols)
    for var, val in v.items():
        vif_rows.append({"model": name, "variable": var, "vif": val, "tolerance": 1 / val,
                         "flag": "high (>10)" if val > 10 else "moderate (5–10)" if val > 5 else "ok (<5)"})
vif_diag = pd.DataFrame(vif_rows)
X3 = df[M3_VARS]
cond_number = np.linalg.cond(((X3 - X3.mean()) / X3.std()).values)
vif_diag.to_csv(TAB / "vif_diagnostics.csv", index=False)
print(f"Condition number (M3, standardized X): {cond_number:.1f}")
vif_diag
"""),
        code("""
bp_lm, bp_p, _, _ = het_breuschpagan(m3.resid, m3.model.exog)
fitted = m3.fittedvalues
infl = m3.get_influence()
cooks = infl.cooks_distance[0]
diag = pd.Series({
    "Breusch-Pagan LM": bp_lm, "Breusch-Pagan p": bp_p,
    "share fitted < 0": (fitted < 0).mean(), "share fitted > 1": (fitted > 1).mean(),
    "max Cook's D": cooks.max(), "n Cook's D > 4/N": int((cooks > 4 / len(df)).sum()),
    "Jarque-Bera p (residuals)": stats.jarque_bera(m3.resid).pvalue,
})
pd.Series(diag).to_frame("value").to_csv(TAB / "m3_diagnostics.csv")
top_infl = (df.assign(cooks_d=cooks, fitted=fitted)
            .nlargest(10, "cooks_d")[["module_id", "defects", "fitted", "cooks_d"] + M3_VARS])
top_infl.to_csv(TAB / "influence_top10.csv", index=False)
display(diag.round(4)); top_infl
"""),
        md("""
**Інтерпретація діагностики.** Для LPM гетероскедастичність є вбудованою ($\\mathrm{Var}(\\varepsilon|X) = p(1-p)$), тому Breusch-Pagan очікувано значущий → HC3 обов'язкові.
Ненормальність залишків теж закладена (бінарна $Y$) і не впливає на консистентність оцінок; при N = 1109 інференс спирається на асимптотику.
"""),
        code("""
res_df = pd.DataFrame({"fitted": fitted, "resid": m3.resid,
                       "status": df.defects.map({0: "чистий", 1: "дефектний"})})
fig = px.scatter(res_df, x="fitted", y="resid", color="status", opacity=0.6,
                 color_discrete_map={"чистий": "#4C78A8", "дефектний": "#E45756"},
                 title="M3: залишки vs прогнозовані значення (LPM)",
                 labels={"fitted": "прогноз P(defect)", "resid": "залишок"})
lw = sm.nonparametric.lowess(res_df.resid, res_df.fitted, frac=0.3)
fig.add_trace(go.Scatter(x=lw[:, 0], y=lw[:, 1], mode="lines", name="LOWESS", line=dict(color="black")))
fig.add_hline(y=0, line_dash="dash")
fig.add_vrect(x0=res_df.fitted.min() - 0.02, x1=0, fillcolor="grey", opacity=0.15, line_width=0,
              annotation_text="прогноз < 0", annotation_position="top left")
style_fig(fig, "fig08_residuals_vs_fitted")
"""),
        code("""
(osm, osr), (slope, intercept, r) = stats.probplot(m3.resid, dist="norm")
fig = go.Figure([go.Scatter(x=osm, y=osr, mode="markers", name="залишки", marker=dict(size=4)),
                 go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="нормальний розподіл",
                            line=dict(color="red"))])
fig.update_layout(title="M3: Q-Q plot залишків", xaxis_title="теоретичні квантилі N(0,1)",
                  yaxis_title="вибіркові квантилі залишків")
style_fig(fig, "fig09_qq_plot")
"""),
        md("""
## 4. Пояснення vs прогноз: 5-fold CV (як оцінювали в Menzies et al., 2007)

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Метрики: ROC-AUC, PR-AUC, F1, Brier.
F1 рахуємо при двох порогах: 0.5 (стандарт) і `p > частка дефектів у train-фолді` (врахування дисбалансу).
Для порівняння з оригіналом додаємо pd (recall) та pf (false-positive rate) при другому порозі.
"""),
        code("""
y = df["defects"].values
log_scale = lambda: [FunctionTransformer(np.log1p), StandardScaler()]
MODELS = {
    "LPM / OLS (M3 vars)": (M3_VARS, lambda: LinearRegression()),
    "Logistic Regression (M3 vars, log1p+scale)": (M3_VARS, lambda: make_pipeline(
        *log_scale(), LogisticRegression(max_iter=5000))),
    "Logistic Regression (21 metrics, log1p+scale)": (ALL_METRICS, lambda: make_pipeline(
        *log_scale(), LogisticRegression(max_iter=5000))),
    "Random Forest (M3 vars)": (M3_VARS, lambda: RandomForestClassifier(
        n_estimators=500, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1)),
    "Random Forest (21 metrics)": (ALL_METRICS, lambda: RandomForestClassifier(
        n_estimators=500, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1)),
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def predict_proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return np.clip(model.predict(X), 0, 1)  # LPM: clip to [0,1] for probabilistic metrics

fold_rows = []
for name, (cols, make) in MODELS.items():
    X = df[cols].values
    for k, (tr, te) in enumerate(skf.split(X, y)):
        m = make().fit(X[tr], y[tr])
        p = predict_proba(m, X[te])
        thr = y[tr].mean()
        yhat = (p > thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], yhat, labels=[0, 1]).ravel()
        fold_rows.append({
            "model": name, "fold": k, "roc_auc": roc_auc_score(y[te], p),
            "pr_auc": average_precision_score(y[te], p),
            "f1_at_0.5": f1_score(y[te], (p > 0.5).astype(int), zero_division=0),
            "f1_at_prevalence": f1_score(y[te], yhat, zero_division=0),
            "pd_recall_at_prevalence": tp / (tp + fn), "pf_at_prevalence": fp / (fp + tn),
            "brier": brier_score_loss(y[te], p),
        })
folds = pd.DataFrame(fold_rows)
metrics = [c for c in folds.columns if c not in ("model", "fold")]
agg = folds.groupby("model", sort=False)[metrics].agg(["mean", "std"])
agg.columns = [f"{m}_{s}" for m, s in agg.columns]
prev = y.mean()
baseline = pd.DataFrame([{"roc_auc_mean": 0.5, "pr_auc_mean": prev, "f1_at_0.5_mean": 0.0,
                          "brier_mean": prev * (1 - prev)}], index=["Baseline (константа = частка дефектів)"])
ml_comparison = pd.concat([agg, baseline]).reset_index().rename(columns={"index": "model"})
ml_comparison.insert(1, "cv", "StratifiedKFold(5, shuffle, rs=42)")
ml_comparison.to_csv(TAB / "ml_comparison.csv", index=False)
folds.to_csv(TAB / "ml_cv_folds.csv", index=False)
ml_comparison[["model"] + [c for c in ml_comparison.columns if c.endswith("_mean")]].round(3)
"""),
        code("""
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(df[ALL_METRICS], y)
imp = pd.Series(rf.feature_importances_, index=ALL_METRICS).sort_values(ascending=False)
imp.rename("impurity_importance").to_frame().assign(rank=range(1, len(imp) + 1)).to_csv(TAB / "rf_feature_importance.csv")
print("Ранг v(G) у RF (21 метрика):", list(imp.index).index("vg") + 1, "з", len(imp))
imp.head(10)
"""),
        md("""
**Пояснення vs прогноз.** Прогностичні метрики показують, *наскільки добре* модулі ранжуються за ризиком;
коефіцієнти M1–M3 показують, *чи несе* `v(G)` інформацію понад розмір. Ці питання різні: модель може мати пристойний AUC,
навіть якщо внесок `v(G)` за фіксованого `loc` нульовий.
"""),
    ]
