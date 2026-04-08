"""
generate_notebook -- Create the analysis.ipynb notebook programmatically.
Part of: Multi-Agent GenAI Flash Crash Study (Financial Innovation, 2025)
Run with: py notebooks/generate_notebook.py
"""
from __future__ import annotations

import os
import sys
import pathlib

import nbformat as nbf

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "analysis.ipynb"


def md(text: str) -> nbf.NotebookNode:
    """Create a markdown cell."""
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    """Create a code cell."""
    return nbf.v4.new_code_cell(text.strip())


def build_notebook() -> nbf.NotebookNode:
    """Build the full analysis notebook."""
    nb = nbf.v4.new_notebook()
    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    cells = []

    # ==================================================================
    # HEADER
    # ==================================================================
    cells.append(md("""
# Multi-Agent GenAI Flash Crash Study — Analysis Notebook

**Computational Asymmetry Theory (CAT)**

*Paper: "Do Homogeneous LLM Agents Create Flash Crashes?"*
*Financial Innovation, 2025*

This notebook processes the Monte Carlo sweep results and generates all
figures and tables for the paper.
"""))

    # ==================================================================
    # SECTION 0: Imports & Setup
    # ==================================================================
    cells.append(md("## Section 0: Imports & Setup"))
    cells.append(code("""
import os, sys, warnings
import pathlib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, optimize
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Project paths
PROJECT_ROOT = pathlib.Path(os.getcwd())
if (PROJECT_ROOT / "src").exists():
    pass
elif (PROJECT_ROOT.parent / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Publication-quality settings
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
})
PALETTE = sns.color_palette("colorblind")
print(f"Project root: {PROJECT_ROOT}")
print(f"Results dir:  {RESULTS_DIR}")
"""))

    # ==================================================================
    # SECTION 1: Load & Validate Results
    # ==================================================================
    cells.append(md("""
## Section 1: Load & Validate Results

Load the master sweep results and check for completeness.
"""))
    cells.append(code("""
# Load master results
master_path = RESULTS_DIR / "master_results.parquet"
if not master_path.exists():
    raise FileNotFoundError(
        f"master_results.parquet not found at {master_path}.\\n"
        "Run: py experiments/run_sweep.py --mock  first."
    )

df = pd.read_parquet(master_path)
print(f"Loaded {len(df)} rows x {len(df.columns)} columns")
print(f"\\nColumns: {list(df.columns)}")
"""))

    cells.append(code("""
# Parameter coverage report
print("=" * 60)
print("  PARAMETER COVERAGE REPORT")
print("=" * 60)
print(f"  Total runs:         {len(df)}")
print(f"  Unique homogeneity: {sorted(df['llm_homogeneity'].unique())}")
print(f"  Unique fractions:   {sorted(df['llm_fraction'].unique())}")
print(f"  Scenarios:          {sorted(df['scenario_name'].unique())}")
print(f"  MC runs per cell:   {df.groupby(['llm_homogeneity','llm_fraction','scenario_name']).size().describe()}")
print(f"\\n  Total API cost:     ${df['total_api_cost_usd'].sum():.4f}")
print(f"  NaN in n*_post:     {df['hawkes_n_star_post'].isna().sum()}")
print("=" * 60)
"""))

    cells.append(code("""
# Descriptive statistics table
desc_cols = [
    "max_drawdown_pct", "hawkes_n_star_post", "kyle_lambda",
    "absorption_ratio", "covar_full", "mean_rolling_vol",
    "recovery_half_life", "crash_duration", "n_trades",
]
available_cols = [c for c in desc_cols if c in df.columns]
desc_stats = df[available_cols].describe().T
desc_stats["median"] = df[available_cols].median()
print("\\n  DESCRIPTIVE STATISTICS (Table 1)")
print(desc_stats.round(4).to_string())
"""))

    # ==================================================================
    # SECTION 2: Main Result — CAT Hypothesis (Figure 1)
    # ==================================================================
    cells.append(md("""
## Section 2: Main Result — CAT Hypothesis Test (Figure 1)

**Core finding**: As LLM homogeneity increases, the branching ratio n* and
crash severity both increase, confirming the Computational Asymmetry Theory.
"""))

    cells.append(code("""
def ci_95(series):
    \"\"\"95% confidence interval.\"\"\"
    n = len(series.dropna())
    if n < 2:
        return np.nan, np.nan
    se = stats.sem(series.dropna())
    ci = se * stats.t.ppf(0.975, df=n - 1)
    return float(series.mean() - ci), float(series.mean() + ci)


def agg_by_homogeneity(df, col, scenario):
    \"\"\"Aggregate metric by homogeneity for a given scenario.\"\"\"
    sub = df[df["scenario_name"].str.contains(scenario, case=False, na=False)]
    if sub.empty:
        return pd.DataFrame()
    grouped = sub.groupby("llm_homogeneity")[col].agg(["mean", "std", "count"])
    grouped["se"] = grouped["std"] / np.sqrt(grouped["count"])
    grouped["ci_lo"] = grouped["mean"] - 1.96 * grouped["se"]
    grouped["ci_hi"] = grouped["mean"] + 1.96 * grouped["se"]
    return grouped


scenarios = ["liquidity_gap", "fat_finger", "news_shock"]
scenario_labels = ["Liquidity Gap", "Fat Finger", "News Shock"]

fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey="row")

for j, (scen, label) in enumerate(zip(scenarios, scenario_labels)):
    # Row 1: n* vs homogeneity
    ax = axes[0, j]
    agg = agg_by_homogeneity(df, "hawkes_n_star_post", scen)
    if not agg.empty:
        ax.plot(agg.index, agg["mean"], "o-", color=PALETTE[j], markersize=5,
                linewidth=1.5, label=label)
        ax.fill_between(agg.index, agg["ci_lo"], agg["ci_hi"],
                        alpha=0.2, color=PALETTE[j])
    ax.axhline(y=1.0, color="#DC2626", linestyle="--", linewidth=1, label="Critical (n*=1)")
    ax.set_xlabel("LLM Homogeneity (H)")
    if j == 0:
        ax.set_ylabel("Branching Ratio n* (post-stress)")
    ax.set_title(label)
    ax.legend(fontsize=8)
    ax.set_xlim(-0.05, 1.05)

    # Row 2: Drawdown vs homogeneity
    ax = axes[1, j]
    agg = agg_by_homogeneity(df, "max_drawdown_pct", scen)
    if not agg.empty:
        ax.plot(agg.index, agg["mean"], "s-", color=PALETTE[j], markersize=5,
                linewidth=1.5, label=label)
        ax.fill_between(agg.index, agg["ci_lo"], agg["ci_hi"],
                        alpha=0.2, color=PALETTE[j])
    ax.set_xlabel("LLM Homogeneity (H)")
    if j == 0:
        ax.set_ylabel("Max Drawdown (%)")
    ax.set_title(label)
    ax.set_xlim(-0.05, 1.05)

fig.suptitle(
    "Figure 1. Computational Asymmetry Theory: branching ratio and crash severity\\n"
    "as functions of LLM agent homogeneity across three stress scenarios.\\n"
    "Error bands represent 95% CI over Monte Carlo replications.",
    fontsize=12, y=1.02,
)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig1_cat_hypothesis.png", dpi=300, bbox_inches="tight")
fig.savefig(FIGURES_DIR / "fig1_cat_hypothesis.pdf", dpi=300, bbox_inches="tight")
plt.show()
print("Figure 1 saved.")
"""))

    # ==================================================================
    # SECTION 3: Mechanism Decomposition (Figure 2)
    # ==================================================================
    cells.append(md("""
## Section 3: Mechanism Decomposition (Figure 2)

For the news_shock scenario, decompose the causal chain:
**high homogeneity → correlated sells → high price impact → self-exciting cascade → flash crash**
"""))

    cells.append(code("""
# Filter to news_shock scenario
ns_df = df[df["scenario_name"].str.contains("news", case=False, na=False)]
h_values = [0.0, 0.4, 0.8, 1.0]
colors = {0.0: PALETTE[0], 0.4: PALETTE[1], 0.8: PALETTE[2], 1.0: PALETTE[3]}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Panel A: Mean values by homogeneity (proxy from aggregates)
ax = axes[0, 0]
for h in h_values:
    sub = ns_df[ns_df["llm_homogeneity"] == h]
    if sub.empty:
        continue
    mean_dd = sub["max_drawdown_pct"].mean()
    mean_price = sub["final_mid_price"].mean()
    ax.bar(f"H={h:.1f}", mean_dd, color=colors[h], alpha=0.8)
ax.set_ylabel("Mean Max Drawdown (%)")
ax.set_title("Panel A: Flash Crash Severity by Homogeneity")

# Panel B: Rolling n* (aggregate proxy)
ax = axes[0, 1]
for h in h_values:
    sub = ns_df[ns_df["llm_homogeneity"] == h]
    if sub.empty:
        continue
    n_star_pre = sub["hawkes_n_star_pre"].mean()
    n_star_post = sub["hawkes_n_star_post"].mean()
    ax.plot([0, 1], [n_star_pre, n_star_post], "o-", color=colors[h],
            markersize=8, linewidth=2, label=f"H={h:.1f}")
ax.set_xticks([0, 1])
ax.set_xticklabels(["Pre-Stress", "Post-Stress"])
ax.set_ylabel("Branching Ratio n*")
ax.set_title("Panel B: n* Jump (Pre → Post Stress)")
ax.axhline(y=1.0, color="#DC2626", linestyle="--", linewidth=1)
ax.legend(fontsize=9)

# Panel C: LLM action correlation
ax = axes[1, 0]
for h in h_values:
    sub = ns_df[ns_df["llm_homogeneity"] == h]
    if sub.empty or "covar_full" not in sub.columns:
        continue
    mean_corr = sub["covar_full"].mean()
    ax.bar(f"H={h:.1f}", mean_corr, color=colors[h], alpha=0.8)
ax.set_ylabel("Mean Pairwise Action Correlation")
ax.set_title("Panel C: LLM Agent Synchronisation")

# Panel D: Kyle's lambda
ax = axes[1, 1]
for h in h_values:
    sub = ns_df[ns_df["llm_homogeneity"] == h]
    if sub.empty:
        continue
    mean_kl = sub["kyle_lambda"].mean()
    ax.bar(f"H={h:.1f}", mean_kl, color=colors[h], alpha=0.8)
ax.set_ylabel("Kyle's Lambda (Price Impact)")
ax.set_title("Panel D: Market Illiquidity by Homogeneity")

fig.suptitle(
    "Figure 2. Mechanism Decomposition: News Shock Scenario\\n"
    "Causal chain: Homogeneity → Correlated Sells → Price Impact → Self-Exciting Cascade",
    fontsize=12, y=1.02,
)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig2_mechanism.png", dpi=300, bbox_inches="tight")
fig.savefig(FIGURES_DIR / "fig2_mechanism.pdf", dpi=300, bbox_inches="tight")
plt.show()
print("Figure 2 saved.")
"""))

    # ==================================================================
    # SECTION 4: Regression Analysis (Table 2)
    # ==================================================================
    cells.append(md("""
## Section 4: Regression Analysis (Table 2)

OLS regression for the empirical backbone of the CAT paper:

$$\\text{max\\_drawdown} = \\beta_0 + \\beta_1 H + \\beta_2 f_{LLM} + \\beta_3 \\text{scenario} + \\beta_4 (H \\times f_{LLM}) + \\varepsilon$$

**Expected**: $\\beta_1 > 0$ (homogeneity increases crash severity) and significant.
"""))

    cells.append(code("""
# Clean data for regression
reg_df = df.dropna(subset=["max_drawdown_pct"]).copy()
reg_df["scenario_clean"] = reg_df["scenario_name"].str.replace("Scenario", "", regex=False)

if len(reg_df) >= 10:
    model = smf.ols(
        "max_drawdown_pct ~ llm_homogeneity + llm_fraction"
        " + C(scenario_clean)"
        " + llm_homogeneity:llm_fraction",
        data=reg_df,
    ).fit()

    print("=" * 70)
    print("  TABLE 2: OLS Regression — Determinants of Flash Crash Severity")
    print("=" * 70)
    print(model.summary())
    print("\\n" + "=" * 70)
    print(f"  Key coefficient: homogeneity = {model.params.get('llm_homogeneity', 'N/A'):.4f}")
    print(f"  p-value:                       {model.pvalues.get('llm_homogeneity', 'N/A'):.4f}")
    print(f"  R-squared:                     {model.rsquared:.4f}")
    print(f"  N observations:                {int(model.nobs)}")
    print("=" * 70)
else:
    print(f"Insufficient data for regression ({len(reg_df)} rows). Run a larger sweep.")
"""))

    # ==================================================================
    # SECTION 5: Regulatory Implications (Figure 3)
    # ==================================================================
    cells.append(md("""
## Section 5: Regulatory Implications (Figure 3)

**Policy recommendation**: Diversity mandates for AI trading systems.

References:
- BIS Working Paper 1062 (2022): "Artificial intelligence in finance"
- Bank of England Discussion Paper (2023): "AI and financial stability"
- IMF Global Financial Stability Report (2024): ch. 3, LLM trading risks
"""))

    cells.append(code("""
fig, ax = plt.subplots(1, 1, figsize=(10, 7))

scenario_colors = {
    "LiquidityGapScenario": PALETTE[0],
    "FatFingerScenario": PALETTE[1],
    "NewsShockScenario": PALETTE[2],
    "liquidity_gap": PALETTE[0],
    "fat_finger": PALETTE[1],
    "news_shock": PALETTE[2],
}

for scen_name in df["scenario_name"].unique():
    sub = df[df["scenario_name"] == scen_name].dropna(subset=["recovery_half_life"])
    if sub.empty:
        continue
    color = scenario_colors.get(scen_name, PALETTE[4])
    label = scen_name.replace("Scenario", "")
    ax.scatter(sub["llm_homogeneity"], sub["recovery_half_life"],
               c=[color] * len(sub), alpha=0.5, s=40, label=label, edgecolors="white",
               linewidth=0.5)

# Fit power-law: recovery ~ a * H^b + c
valid = df.dropna(subset=["recovery_half_life"])
if len(valid) >= 5:
    try:
        def power_law(x, a, b, c):
            return a * np.power(x + 0.01, b) + c
        popt, _ = optimize.curve_fit(
            power_law,
            valid["llm_homogeneity"].values,
            valid["recovery_half_life"].values,
            p0=[10, 1.5, 5],
            maxfev=5000,
        )
        x_fit = np.linspace(0, 1, 100)
        y_fit = power_law(x_fit, *popt)
        ax.plot(x_fit, y_fit, "--", color="#DC2626", linewidth=2,
                label=f"Power-law fit (b={popt[1]:.2f})")
    except Exception as e:
        print(f"Power-law fit failed: {e}")

ax.set_xlabel("LLM Homogeneity (H)")
ax.set_ylabel("Recovery Half-Life (ticks)")
ax.set_title(
    "Figure 3. Recovery Time vs Agent Homogeneity\\n"
    "Higher homogeneity → longer recovery → greater systemic risk"
)
ax.legend(fontsize=9)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig3_regulatory.png", dpi=300, bbox_inches="tight")
fig.savefig(FIGURES_DIR / "fig3_regulatory.pdf", dpi=300, bbox_inches="tight")
plt.show()
print("Figure 3 saved.")
"""))

    # ==================================================================
    # SECTION 6: Robustness Checks
    # ==================================================================
    cells.append(md("""
## Section 6: Robustness Checks

Test whether qualitative results hold under alternative parameterisations.
These are computed from the existing sweep data (varying `llm_fraction` as a proxy
for agent count scaling) and reported as deviation from baseline.
"""))

    cells.append(code("""
print("=" * 70)
print("  ROBUSTNESS CHECK: Sensitivity to LLM Fraction")
print("=" * 70)

# Group by llm_fraction and homogeneity, compute key metrics
robustness_cols = ["max_drawdown_pct", "hawkes_n_star_post", "kyle_lambda"]
available_robust = [c for c in robustness_cols if c in df.columns]

for col in available_robust:
    print(f"\\n  Metric: {col}")
    pivot = df.pivot_table(
        values=col, index="llm_homogeneity",
        columns="llm_fraction", aggfunc="mean",
    )
    print(pivot.round(4).to_string())

# Qualitative consistency check
print("\\n" + "-" * 70)
print("  QUALITATIVE CONSISTENCY:")
ns_only = df[df["scenario_name"].str.contains("news", case=False, na=False)]
if len(ns_only) >= 4:
    low_h = ns_only[ns_only["llm_homogeneity"] <= 0.2]
    high_h = ns_only[ns_only["llm_homogeneity"] >= 0.8]
    for col in available_robust:
        low_mean = low_h[col].mean()
        high_mean = high_h[col].mean()
        direction = "HIGHER" if high_mean > low_mean else "LOWER"
        print(f"    {col}: H>=0.8 is {direction} than H<=0.2 "
              f"({high_mean:.4f} vs {low_mean:.4f})")
print("-" * 70)
"""))

    # ==================================================================
    # SECTION 7: Paper Draft Outputs
    # ==================================================================
    cells.append(md("""
## Section 7: Paper Draft Outputs

Auto-generate LaTeX tables and save all figures for the paper.
"""))

    cells.append(code(r"""
# --- LaTeX Table 1: Descriptive Statistics ---
desc_cols = [
    "max_drawdown_pct", "hawkes_n_star_post", "kyle_lambda",
    "recovery_half_life", "n_trades",
]
available_desc = [c for c in desc_cols if c in df.columns]
desc = df[available_desc].describe().T[["mean", "std", "min", "50%", "max"]]
desc.columns = ["Mean", "SD", "Min", "Median", "Max"]

latex_table1 = desc.round(4).to_latex(
    caption="Descriptive Statistics of Simulation Outcomes",
    label="tab:descriptive",
)
print("% ===== LaTeX Table 1 =====")
print(latex_table1)

# Save to file
with open(FIGURES_DIR / "table1_descriptive.tex", "w") as f:
    f.write(latex_table1)

# --- LaTeX Table 2: Regression ---
if "model" in dir():
    latex_table2 = model.summary().as_latex()
    print("\n% ===== LaTeX Table 2 =====")
    print(latex_table2)
    with open(FIGURES_DIR / "table2_regression.tex", "w") as f:
        f.write(latex_table2)

# --- Summary for Data Availability section ---
print("\n" + "=" * 70)
print("  PAPER METADATA (for Data Availability section)")
print("=" * 70)
print(f"  Total simulation runs:  {len(df)}")
print(f"  Total API cost (USD):   ${df['total_api_cost_usd'].sum():.4f}")
total_wall = df["wall_time_s"].sum() if "wall_time_s" in df.columns else 0
print(f"  Total compute time:     {total_wall:.1f} s ({total_wall/3600:.2f} h)")
print(f"  Figures saved to:       {FIGURES_DIR}")
print("=" * 70)

# List all saved figures
import glob
figs = sorted(glob.glob(str(FIGURES_DIR / "*.*")))
print(f"\n  Generated artifacts ({len(figs)} files):")
for f in figs:
    print(f"    {os.path.basename(f)}")
"""))

    nb.cells = cells
    return nb


def main() -> None:
    nb = build_notebook()
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook written to: {NOTEBOOK_PATH}")
    print(f"Cells: {len(nb.cells)} ({sum(1 for c in nb.cells if c.cell_type == 'code')} code, "
          f"{sum(1 for c in nb.cells if c.cell_type == 'markdown')} markdown)")


if __name__ == "__main__":
    main()
