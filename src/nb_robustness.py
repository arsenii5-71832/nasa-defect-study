"""Cells for notebooks/03_robustness.ipynb."""


def cells(md, code):
    return [
        md("""
# 03 — Перевірки стійкості та плацебо-тести

Базова специфікація — **M3**: `defects ~ vg + loc + evg + ivg + b + d` (OLS, HC3). У кожній перевірці змінюємо **одну** умову.

| # | Перевірка | Що змінюється |
|---|---|---|
| R1 | Логарифмування | `log1p(vg)`, `log1p(loc)` замість рівнів |
| R2 | Без викидів | виключено топ-1% модулів за `loc` |
| R3 | Logit + AME | логістична регресія (робастні SE), середні граничні ефекти |
| R4 | Розширення на `pc3` | та сама M3 на іншому супутниковому проєкті NASA |
| R5 | Без метрик Холстеда | прибрано `b`, `d` (усунення мультиколінеарності) |

Додатково (з плану): без дублікатів, без `dq_flag`, буквальна специфікація `vg + loc + branch_count` (для демонстрації колінеарності).
Плацебо: permutation test (1000 ітерацій, seed = 42) і випадковий шум як «фальшивий» предиктор.
"""),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src" if Path.cwd().name == "notebooks" else Path.cwd() / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf

from analysis_utils import RANDOM_STATE, PROC, TAB, SPEC, M3_VARS, fit_lpm, vif_table, style_fig

np.random.seed(RANDOM_STATE)
pd.set_option("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4f}".format)
pc1 = pd.read_csv(PROC / "pc1_clean.csv")
pc3 = pd.read_csv(PROC / "pc3_clean.csv")
BASE = SPEC["M3"]
print(BASE, "| pc1:", pc1.shape, "| pc3:", pc3.shape)
"""),
        md("## 1. Таблиця стійкості"),
        code("""
def ols_row(check, group, data, formula, main, dataset="pc1"):
    r = fit_lpm(formula, data)
    lo, hi = r.conf_int().loc[main]
    rhs = [t.strip() for t in formula.split("~")[1].split("+")]
    vif_main = vif_table(data, rhs).get(main) if len(rhs) > 1 else 1.0
    sd = data[main].std()
    return {"check": check, "group": group, "dataset": dataset, "estimator": "OLS-LPM (HC3)",
            "formula": formula, "main_var": main, "coef": r.params[main], "se": r.bse[main],
            "ci_low": lo, "ci_high": hi, "p_value": r.pvalues[main], "N": int(r.nobs),
            "r2": r.rsquared, "r2_type": "R2", "coef_pp_per_sd": 100 * r.params[main] * sd,
            "ci_low_pp_per_sd": 100 * lo * sd, "ci_high_pp_per_sd": 100 * hi * sd, "vif_main": vif_main}

def logit_ame_row(check, group, data, formula, main, dataset="pc1"):
    m = smf.logit(formula, data=data)
    try:
        r = m.fit(disp=0, method="newton", maxiter=200, cov_type="HC0")
    except Exception:
        r = m.fit(disp=0, method="bfgs", maxiter=5000, cov_type="HC0")
    ame = r.get_margeff(at="overall", method="dydx").summary_frame()
    row = ame.loc[main]
    coef, se, p, lo, hi = row.iloc[0], row.iloc[1], row.iloc[3], row.iloc[4], row.iloc[5]
    sd = data[main].std()
    return {"check": check, "group": group, "dataset": dataset, "estimator": "Logit AME (robust HC0, delta method)",
            "formula": formula, "main_var": main, "coef": coef, "se": se, "ci_low": lo, "ci_high": hi,
            "p_value": p, "N": int(r.nobs), "r2": r.prsquared, "r2_type": "McFadden pseudo-R2",
            "coef_pp_per_sd": 100 * coef * sd, "ci_low_pp_per_sd": 100 * lo * sd, "ci_high_pp_per_sd": 100 * hi * sd,
            "vif_main": np.nan, "logit_coef": r.params[main], "logit_p": r.pvalues[main], "converged": r.mle_retvals["converged"]}

loc_p99 = pc1["loc"].quantile(0.99)
rows = [
    ols_row("R0: Базова M3", "baseline", pc1, BASE, "vg"),
    ols_row("R1: log1p(v(G)), log1p(loc)", "required", pc1,
            "defects ~ log_vg + log_loc + evg + ivg + b + d", "log_vg"),
    ols_row(f"R2: без топ-1% за loc (loc > {loc_p99:.0f})", "required", pc1[pc1["loc"] <= loc_p99], BASE, "vg"),
    logit_ame_row("R3: Logit + AME", "required", pc1, BASE, "vg"),
    ols_row("R4: розширення на pc3", "required", pc3, BASE, "vg", dataset="pc3"),
    ols_row("R5: без метрик Холстеда (vg + loc + evg + ivg)", "required", pc1,
            "defects ~ vg + loc + evg + ivg", "vg"),
    ols_row("A1: без точних дублікатів", "additional", pc1[pc1.is_duplicate == 0], BASE, "vg"),
    ols_row("A2: без рядків з dq_flag", "additional", pc1[pc1.dq_flag == 0], BASE, "vg"),
    ols_row("A3: буквально vg + loc + branch_count", "additional", pc1,
            "defects ~ vg + loc + branch_count", "vg"),
    ols_row("A4: pc3, log1p(v(G)), log1p(loc)", "additional", pc3,
            "defects ~ log_vg + log_loc + evg + ivg + b + d", "log_vg", dataset="pc3"),
    logit_ame_row("A5: pc3, Logit + AME", "additional", pc3, BASE, "vg", dataset="pc3"),
]
rob = pd.DataFrame(rows)
rob["criterion_met"] = (rob.coef > 0) & (rob.ci_low > 0)
rob.to_csv(TAB / "robustness_table.csv", index=False)
rob[["check", "main_var", "coef", "ci_low", "ci_high", "p_value", "N", "r2", "coef_pp_per_sd", "vif_main", "criterion_met"]]
"""),
        md("""
> **Чому R5 — не `vg + loc + branch_count`?** `branch_count` ≈ 2·v(G) − 1 (кореляція ≈ 1), тобто це не «аналог», а дублікат головного фактора.
> Рядок A3 показує наслідок: VIF при `vg` вибухає і коефіцієнт стає неінтерпретованим. Тому в R5 прибираємо метрики Холстеда (`b`, `d`), залишаючи метрики McCabe + розмір.
"""),
        code("""
plot_df = rob.iloc[::-1]
fig = go.Figure(go.Scatter(
    x=plot_df.coef_pp_per_sd, y=plot_df.check, mode="markers",
    marker=dict(size=11, color=np.where(plot_df.criterion_met, "#2CA02C", "#D62728")),
    error_x=dict(type="data", symmetric=False, array=plot_df.ci_high_pp_per_sd - plot_df.coef_pp_per_sd,
                 arrayminus=plot_df.coef_pp_per_sd - plot_df.ci_low_pp_per_sd)))
fig.add_vline(x=0, line_dash="dash")
fig.update_layout(title="Стійкість ефекту v(G): п.п. ймовірності дефекту на +1 SD головного фактора (95% ДІ)",
                  xaxis_title="Δ P(defect), п.п. на 1 SD", margin=dict(l=380))
style_fig(fig, "fig10_robustness_forest", width=1200, height=600)
"""),
        md("## 2. Плацебо 1: permutation test для `v(G)` (1000 ітерацій, seed = 42)"),
        code("""
B = 1000
rng = np.random.default_rng(RANDOM_STATE)
X = np.column_stack([np.ones(len(pc1)), pc1[M3_VARS].values.astype(float)])
yv = pc1["defects"].values.astype(float)
obs = np.linalg.lstsq(X, yv, rcond=None)[0][1]          # column 1 = vg
fake = np.empty(B)
Xp = X.copy()
for b in range(B):
    Xp[:, 1] = rng.permutation(X[:, 1])
    fake[b] = np.linalg.lstsq(Xp, yv, rcond=None)[0][1]
p_two = (np.sum(np.abs(fake) >= abs(obs)) + 1) / (B + 1)
p_one = (np.sum(fake >= obs) + 1) / (B + 1)
pd.DataFrame({"iteration": np.arange(1, B + 1), "coef_vg_permuted": fake}).to_csv(
    TAB / "permutation_distribution.csv", index=False)
print(f"observed β(vg) = {obs:.5f}; permuted mean = {fake.mean():.5f}, sd = {fake.std():.5f}")
print(f"empirical p (two-sided) = {p_two:.4f}; one-sided (β > 0) = {p_one:.4f}")
"""),
        code("""
fig = px.histogram(x=fake, nbins=50, title="Permutation test: розподіл β(v(G)) після перемішування (B = 1000)",
                   labels={"x": "β(v(G)) у M3 з перемішаною v(G)"})
fig.add_vline(x=obs, line_color="red", line_width=3, annotation_text=f"спостережене β = {obs:.4f}")
style_fig(fig, "fig11_permutation_distribution")
"""),
        md("## 3. Плацебо 2: випадковий шум як предиктор"),
        code("""
rng_noise = np.random.default_rng(RANDOM_STATE)
pc1_noise = pc1.assign(noise=rng_noise.normal(0, 1, len(pc1)))
r_noise = fit_lpm(BASE + " + noise", pc1_noise)
r_base = fit_lpm(BASE, pc1)
noise_p = r_noise.pvalues["noise"]

# Додатково: частота хибних «відкриттів» шуму на 1000 незалежних реалізаціях (очікувано ≈ 5%)
noise_ps = np.array([fit_lpm(BASE + " + noise", pc1.assign(noise=rng_noise.normal(0, 1, len(pc1)))).pvalues["noise"]
                     for _ in range(B)])

placebo = pd.DataFrame([
    {"test": "Permutation test (v(G) shuffled)", "iterations": B, "seed": RANDOM_STATE,
     "observed_coef_vg": obs, "placebo_coef_mean": fake.mean(), "placebo_coef_sd": fake.std(),
     "placebo_coef_q2.5": np.quantile(fake, .025), "placebo_coef_q97.5": np.quantile(fake, .975),
     "p_value": p_two, "p_value_one_sided": p_one,
     "passed": bool(p_two < 0.05),
     "interpretation": "passed = справжній β(v(G)) виходить за межі нульового розподілу"},
    {"test": "Random noise feature N(0,1) in M3", "iterations": 1, "seed": RANDOM_STATE,
     "observed_coef_vg": r_noise.params["vg"], "placebo_coef_mean": r_noise.params["noise"],
     "placebo_coef_sd": r_noise.bse["noise"], "p_value": noise_p,
     "passed": bool(noise_p >= 0.05),
     "interpretation": "passed = шум НЕ значущий; β(v(G)) не змінюється від додавання шуму"},
    {"test": "Random noise feature: false-positive rate over 1000 draws", "iterations": B, "seed": RANDOM_STATE,
     "placebo_coef_mean": np.nan, "p_value": np.mean(noise_ps < 0.05),
     "passed": bool(abs(np.mean(noise_ps < 0.05) - 0.05) < 0.02),
     "interpretation": "p_value тут = частка p<0.05 серед 1000 шумових предикторів (очікувано ≈ 0.05; перевірка калібрування HC3)"},
])
placebo.to_csv(TAB / "placebo_results.csv", index=False)
print(f"β(vg) без шуму = {r_base.params['vg']:.5f}, з шумом = {r_noise.params['vg']:.5f}")
placebo
"""),
        md("## 4. Підсумок за гіпотезами H1–H3 та критерієм успіху"),
        code("""
main = pd.read_csv(TAB / "regression_main_table.csv")
vg = main.query("variable == 'vg'").set_index("model")
r4 = rob.set_index("check").loc["R4: розширення на pc3"]
crit_m3 = (vg.loc["M3", "coef"] > 0) and (vg.loc["M3", "ci_low"] > 0)
n_req_ok = int(rob.loc[rob.group == "required", "criterion_met"].sum())
h2_shrink = 1 - abs(vg.loc["M4_H2", "coef"]) / abs(vg.loc["M2", "coef"])
hyp = pd.DataFrame([
    {"hypothesis": "Критерій успіху (Етап 3А): β(vg) > 0 і ДІ M3 не перетинає 0",
     "evidence": f"M3: β = {vg.loc['M3','coef']:.5f} [{vg.loc['M3','ci_low']:.5f}; {vg.loc['M3','ci_high']:.5f}], p = {vg.loc['M3','p_value']:.4f}",
     "verdict": "підтверджено" if crit_m3 else "не підтверджено"},
    {"hypothesis": "H1: вища v(G) → вища P(defect), також за контролю loc",
     "evidence": "; ".join(f"{m}: β = {vg.loc[m,'coef']:.5f} (p = {vg.loc[m,'p_value']:.3g})" for m in ["M1", "M2", "M3"]),
     "verdict": "підтверджено" if crit_m3 else ("лише без контролю розміру" if vg.loc["M1", "ci_low"] > 0 else "не підтверджено")},
    {"hypothesis": "H2: додавання n, v, e зменшує |β(vg)| (M2 → M4)",
     "evidence": f"M2: {vg.loc['M2','coef']:.5f} → M4: {vg.loc['M4_H2','coef']:.5f} (зміна {100*h2_shrink:+.1f}% у бік зменшення)",
     "verdict": "підтверджено" if h2_shrink > 0 else "не підтверджено"},
    {"hypothesis": "H3: зв'язок зберігається на pc3 (M3)",
     "evidence": f"pc3: β = {r4.coef:.5f} [{r4.ci_low:.5f}; {r4.ci_high:.5f}], p = {r4.p_value:.4f}",
     "verdict": "підтверджено" if r4.criterion_met else "не підтверджено"},
    {"hypothesis": "Стійкість: частка обов'язкових перевірок R1–R5, де критерій виконано",
     "evidence": f"{n_req_ok} з 5",
     "verdict": "—"},
])
hyp.to_csv(TAB / "hypotheses_results.csv", index=False)
hyp
"""),
    ]
