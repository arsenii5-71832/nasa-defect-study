"""Shared helpers for regression notebooks (02, 03)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"

# Pre-registered specifications (docs/research_plan.md, Stage 6)
SPEC = {
    "M1": "defects ~ vg",
    "M2": "defects ~ vg + loc",
    "M3": "defects ~ vg + loc + evg + ivg + b + d",
    "M4_H2": "defects ~ vg + loc + n + v + e",
}
M3_VARS = ["vg", "loc", "evg", "ivg", "b", "d"]
ALL_METRICS = [
    "loc", "vg", "evg", "ivg", "n", "v", "l", "d", "i", "e", "b", "t",
    "loc_code", "loc_comment", "loc_blank", "loc_code_and_comment",
    "uniq_op", "uniq_opnd", "total_op", "total_opnd", "branch_count",
]


def fit_lpm(formula: str, data: pd.DataFrame):
    """OLS Linear Probability Model with HC3 robust SEs."""
    return smf.ols(formula, data=data).fit(cov_type="HC3")


def tidy(res, model: str) -> pd.DataFrame:
    ci = res.conf_int()
    sd = res.model.data.frame.std(numeric_only=True)
    out = pd.DataFrame({
        "model": model,
        "variable": res.params.index,
        "coef": res.params.values,
        "se_hc3": res.bse.values,
        "ci_low": ci[0].values,
        "ci_high": ci[1].values,
        "t": res.tvalues.values,
        "p_value": res.pvalues.values,
    })
    out["coef_pp"] = out["coef"] * 100
    out["coef_pp_per_sd"] = [c * 100 * sd.get(v, np.nan) if v != "Intercept" else np.nan
                             for v, c in zip(out.variable, out.coef)]
    out["N"] = int(res.nobs)
    out["r2"] = res.rsquared
    out["adj_r2"] = res.rsquared_adj
    return out


def vif_table(data: pd.DataFrame, cols: list[str]) -> pd.Series:
    X = sm.add_constant(data[cols].astype(float))
    return pd.Series(
        [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])], index=cols
    )


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def style_fig(fig, name: str, width: int = 1000, height: int = 560):
    fig.update_layout(template="plotly_white", font=dict(size=13))
    fig.write_html(FIG / f"{name}.html", include_plotlyjs="cdn")
    try:
        fig.write_image(FIG / f"{name}.png", width=width, height=height, scale=2)
    except Exception as exc:  # pragma: no cover
        print("PNG export skipped:", exc)
    return fig
