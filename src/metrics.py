"""
metrics -- Systemic risk metrics for the flash crash ABM.
Part of: Multi-Agent GenAI Flash Crash Study (Financial Innovation, 2025)
Hardware: i9-11950H . RTX A2000 4 GB . 32 GB RAM
Run with: py src/metrics.py
"""
from __future__ import annotations

import os
# Set thread limits BEFORE numpy import to prevent oversubscription in workers
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import logging
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


# ===================================================================
# compute_covar (CoVaR-style correlated action measure)
# ===================================================================
def compute_covar(agent_action_matrix: np.ndarray) -> float:
    """
    CoVaR-style conditional systemic risk measure.

    Args:
        agent_action_matrix: Shape ``(n_ticks, n_llm_agents)``.
            Values are ``{-1: sell, 0: hold, 1: buy}``.

    Returns:
        Average pairwise Pearson correlation of agent actions -- our
        proxy for simultaneous correlated selling (the computational
        asymmetry signal).
    """
    if agent_action_matrix.ndim != 2:
        return float("nan")
    n_ticks, n_agents = agent_action_matrix.shape
    if n_ticks < 2 or n_agents < 2:
        return float("nan")

    corr_matrix = np.corrcoef(agent_action_matrix.T)  # (n_agents x n_agents)
    n = corr_matrix.shape[0]
    upper_idx = np.triu_indices(n, k=1)
    values = corr_matrix[upper_idx]
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if len(finite) > 0 else float("nan")


# ===================================================================
# compute_absorption_ratio (Kritzman et al. 2011)
# ===================================================================
def compute_absorption_ratio(
    lob_depth_matrix: np.ndarray,
    n_components: int = 5,
) -> float:
    """
    Fraction of LOB depth variance explained by top *n_components* PCA
    components.

    Adapted from Kritzman et al. (2011).

    Args:
        lob_depth_matrix: Shape ``(n_ticks, n_price_levels)`` -- volume
            at each LOB level over time.
        n_components: Number of principal components.

    Returns:
        Absorption ratio in [0, 1].  High AR -> market structure is
        fragile (few modes drive most variance).
    """
    if lob_depth_matrix.shape[0] < n_components + 1:
        return float("nan")

    # Ensure enough non-zero variance columns
    col_var = np.var(lob_depth_matrix, axis=0)
    valid_cols = col_var > 1e-12
    if np.sum(valid_cols) < n_components:
        return float("nan")

    pca = PCA(n_components=n_components)
    pca.fit(lob_depth_matrix[:, valid_cols])
    return float(pca.explained_variance_ratio_.sum())


# ===================================================================
# compute_kyle_lambda (Price Impact)
# ===================================================================
def compute_kyle_lambda(
    trade_log: list[dict],
    mid_price_history: list[float],
) -> float:
    """
    Kyle's lambda: price impact coefficient from OLS regression.

    Regression:
        delta_mid_price(t) = lambda * signed_order_flow(t) + epsilon

    signed_order_flow = buy_volume - sell_volume per tick.
    Higher lambda -> less liquid, larger price impact per unit flow.

    Uses OLS from statsmodels.
    """
    n = len(mid_price_history)
    if n < 3:
        return float("nan")

    delta_mid = np.diff(mid_price_history)  # length n-1

    ofi = np.zeros(n - 1)
    for t in range(1, n):
        tick_trades = [tr for tr in trade_log if tr["tick"] == t]
        buy_vol  = sum(tr["qty"] for tr in tick_trades if tr.get("side") == "buy")
        sell_vol = sum(tr["qty"] for tr in tick_trades if tr.get("side") == "sell")
        ofi[t - 1] = buy_vol - sell_vol

    if np.std(ofi) < 1e-9:
        return 0.0  # no variation in OFI -- can't estimate

    X = sm.add_constant(ofi)
    result = sm.OLS(delta_mid, X).fit()
    return float(result.params[1])


# ===================================================================
# rolling_realized_volatility
# ===================================================================
def rolling_realized_volatility(
    mid_price_history: list[float],
    window: int = 20,
) -> np.ndarray:
    """
    Compute rolling realized volatility (std of log returns over *window* ticks).

    Returns:
        1-D array of length ``len(mid_price_history) - 1``, with NaN
        for the first ``window - 1`` positions.
    """
    prices = np.array(mid_price_history, dtype=np.float64)
    if len(prices) < 2:
        return np.array([])

    log_ret = np.diff(np.log(prices + 1e-15))
    n = len(log_ret)
    vol = np.full(n, np.nan)

    for i in range(window - 1, n):
        vol[i] = float(np.std(log_ret[i - window + 1 : i + 1]))

    return vol


# ===================================================================
# llm_action_correlation (from SKILL_fin_domain)
# ===================================================================
def llm_action_correlation(
    action_matrix: np.ndarray,
    tick_start: int,
    tick_end: int,
) -> float:
    """
    Mean pairwise Pearson correlation of LLM agent actions in
    ``[tick_start, tick_end]``.

    High correlation = agents acting simultaneously = Computational
    Asymmetry signal.

    Args:
        action_matrix: Shape ``(n_ticks, n_llm_agents)``, values
            ``{-1, 0, +1}``.
        tick_start: Start of window (inclusive).
        tick_end: End of window (exclusive).

    Returns:
        Mean pairwise Pearson r, or NaN if insufficient data.
    """
    window = action_matrix[tick_start:tick_end, :]
    if window.shape[0] < 2 or window.shape[1] < 2:
        return float("nan")

    corr_matrix = np.corrcoef(window.T)
    n = corr_matrix.shape[0]
    upper_idx = np.triu_indices(n, k=1)
    values = corr_matrix[upper_idx]
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if len(finite) > 0 else float("nan")


# ===================================================================
# compute_crash_metrics (standalone, per SKILL_fin_domain)
# ===================================================================
def compute_crash_metrics(
    mid_prices: list[float],
    trigger_tick: int,
    window: int = 200,
) -> dict:
    """
    Compute flash crash statistics in ``[trigger_tick, trigger_tick + window]``.

    Returns:
        Dict with max_drawdown_pct, trough_tick, recovery_half_life,
        crash_duration, pre_crash_price, trough_price.
    """
    prices = np.array(mid_prices[trigger_tick: trigger_tick + window])
    pre_price = float(mid_prices[trigger_tick]) if trigger_tick < len(mid_prices) else 100.0

    if len(prices) == 0:
        return {
            "max_drawdown_pct": float("nan"),
            "recovery_half_life": window,
            "crash_duration": window,
            "pre_crash_price": pre_price,
            "trough_price": pre_price,
            "trough_tick": trigger_tick,
        }

    trough_idx = int(np.argmin(prices))
    trough = float(prices[trough_idx])
    drawdown = (pre_price - trough) / (pre_price + 1e-9) * 100.0

    # 50% recovery (half-life)
    target_50 = pre_price - 0.50 * (pre_price - trough)
    idx_50 = np.where(prices[trough_idx:] >= target_50)[0]
    half_life = int(idx_50[0]) if len(idx_50) > 0 else window

    # 95% recovery (crash duration)
    target_95 = pre_price - 0.05 * (pre_price - trough)
    idx_95 = np.where(prices[trough_idx:] >= target_95)[0]
    crash_dur = int(idx_95[0]) if len(idx_95) > 0 else window

    return {
        "max_drawdown_pct": round(drawdown, 4),
        "trough_tick": trigger_tick + trough_idx,
        "recovery_half_life": half_life,
        "crash_duration": crash_dur,
        "pre_crash_price": pre_price,
        "trough_price": trough,
    }


# ===================================================================
# compute_all_metrics (master aggregator)
# ===================================================================
def compute_all_metrics(model: Any) -> dict:
    """
    Master function.  Calls all the above + crash metrics from
    ``model.compute_crash_metrics()``.

    Returns a flat dict suitable for one row of results DataFrame.
    Adds: run_id, llm_homogeneity, llm_fraction, scenario_name,
    total_api_cost_usd.
    """
    from src.hawkes import HawkesEstimator, extract_adverse_events

    lob = model.lob
    mid_prices = lob.mid_price_history
    trade_log = lob.trade_log

    # Resolve trigger tick from the active scenario, fallback to 400
    trigger_tick = 400
    if hasattr(model, "active_scenario") and model.active_scenario is not None:
        trigger_tick = getattr(model.active_scenario, "trigger_tick", 400)
    # Clamp to valid range
    trigger_tick = min(trigger_tick, max(0, len(mid_prices) - 1))

    # --- Crash metrics ---
    crash = compute_crash_metrics(mid_prices, trigger_tick)

    # --- Hawkes n* pre/post ---
    all_events = extract_adverse_events(mid_prices)
    est = HawkesEstimator()

    pre_start = max(0, trigger_tick - 200)
    pre_events = all_events[
        (all_events >= pre_start) & (all_events < trigger_tick)
    ]
    post_events = all_events[
        (all_events >= trigger_tick) & (all_events < trigger_tick + 200)
    ]

    pre_result = est.fit(pre_events - pre_start, float(trigger_tick - pre_start))
    post_result = est.fit(post_events - trigger_tick, 200.0)

    # --- Kyle's lambda ---
    kyle_lam = compute_kyle_lambda(trade_log, mid_prices)

    # --- Absorption ratio ---
    depth_matrix = model.get_depth_matrix() if hasattr(model, "get_depth_matrix") else np.empty((0, 1))
    ar = compute_absorption_ratio(depth_matrix)

    # --- LLM action correlation (CoVaR proxy) ---
    from src.agents import LLMAgent
    llm_agents = [
        a for a in model.schedule.agents if isinstance(a, LLMAgent)
    ]

    if llm_agents and len(llm_agents[0].action_history) > 0:
        max_len = max(len(a.action_history) for a in llm_agents)
        action_mat = np.zeros((max_len, len(llm_agents)), dtype=np.float64)
        for j, a in enumerate(llm_agents):
            action_mat[:len(a.action_history), j] = a.action_history

        # CoVaR on full run
        covar_full = compute_covar(action_mat)
        # CoVaR on post-stress window
        post_start = min(trigger_tick, max_len)
        post_end = min(trigger_tick + 200, max_len)
        llm_corr = llm_action_correlation(action_mat, post_start, post_end)
    else:
        covar_full = float("nan")
        llm_corr = float("nan")

    # --- Rolling volatility ---
    vol = rolling_realized_volatility(mid_prices)
    finite_vol = vol[np.isfinite(vol)]
    mean_vol = float(np.mean(finite_vol)) if len(finite_vol) > 0 else float("nan")

    # --- API cost ---
    total_api_cost = sum(
        getattr(a, "cost_usd", 0.0) for a in model.schedule.agents
    )

    # --- Assemble flat dict ---
    out = {
        "run_id": model.run_id,
        "scenario_name": (
            type(model.active_scenario).__name__
            if model.active_scenario else "none"
        ),
        "llm_homogeneity": model.config["agents"].get("llm_homogeneity", 0.0),
        "llm_fraction": model.config["agents"]["llm_fraction"],
        "n_ticks": len(mid_prices),
        "n_trades": len(trade_log),
        "final_mid_price": mid_prices[-1] if mid_prices else float("nan"),
        # Crash metrics
        "max_drawdown_pct": crash["max_drawdown_pct"],
        "trough_tick": crash["trough_tick"],
        "recovery_half_life": crash["recovery_half_life"],
        "crash_duration": crash["crash_duration"],
        "pre_crash_price": crash["pre_crash_price"],
        "trough_price": crash["trough_price"],
        # Hawkes
        "hawkes_n_star_pre": pre_result["n_star"],
        "hawkes_n_star_post": post_result["n_star"],
        "hawkes_mu_post": post_result["mu"],
        "hawkes_alpha_post": post_result["alpha"],
        "hawkes_beta_post": post_result["beta"],
        "hawkes_converged_post": post_result["converged"],
        "n_adverse_events_pre": pre_result["n_events"],
        "n_adverse_events_post": post_result["n_events"],
        # Systemic risk
        "kyle_lambda": kyle_lam,
        "absorption_ratio": ar,
        "llm_action_corr": llm_corr,
        "covar_full": covar_full,
        "mean_rolling_vol": mean_vol,
        # Cost
        "total_api_cost_usd": total_api_cost,
    }

    return out


# ===================================================================
# Statistical helpers (for analysis notebook)
# ===================================================================
def ci_95(series: pd.Series) -> tuple[float, float]:
    """95% confidence interval for a series of MC replications."""
    n = len(series)
    if n < 2:
        return float("nan"), float("nan")
    se = stats.sem(series)
    ci = se * stats.t.ppf(0.975, df=n - 1)
    return float(series.mean() - ci), float(series.mean() + ci)


def run_regression(results_df: pd.DataFrame) -> Any:
    """
    Table 2 regression.  Run after sweep completes.

    DV: max_drawdown_pct
    IVs: llm_homogeneity, llm_fraction, scenario dummies, interaction.
    """
    import statsmodels.formula.api as smf

    model = smf.ols(
        "max_drawdown_pct ~ llm_homogeneity + llm_fraction"
        " + C(scenario_name)"
        " + llm_homogeneity:llm_fraction",
        data=results_df.dropna(subset=["max_drawdown_pct"]),
    ).fit()
    return model


# ===================================================================
# Self-contained test (Cell 6 prescribed tests)
# ===================================================================
if __name__ == "__main__":
    import sys

    print("=== Testing metrics.py ===")
    errors = 0

    # ------------------------------------------------------------------
    # Test 1: kyle_lambda
    # ------------------------------------------------------------------
    try:
        # Synthetic trade log: buy-heavy ticks should push price up
        mid_prices = list(np.cumsum(np.random.default_rng(42).normal(0.01, 0.1, size=200)) + 100.0)
        trade_log = []
        rng = np.random.default_rng(42)
        for t in range(1, len(mid_prices)):
            n_trades = rng.integers(1, 5)
            for _ in range(n_trades):
                side = "buy" if rng.random() > 0.4 else "sell"
                trade_log.append({
                    "tick": t, "aggressor_id": 1, "passive_id": 2,
                    "price": mid_prices[t], "qty": rng.integers(1, 5),
                    "side": side,
                })
        kl = compute_kyle_lambda(trade_log, mid_prices)
        assert np.isfinite(kl), f"kyle_lambda is not finite: {kl}"
        print(f"  [PASS] Test 1: kyle_lambda = {kl:.6f}")
    except AssertionError as e:
        print(f"  [FAIL] Test 1: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 2: crash metrics
    # ------------------------------------------------------------------
    try:
        # Synthetic crash: price drops from 100 to 95 at tick 50 then recovers
        prices = [100.0] * 50 + [100 - i * 1.0 for i in range(6)] + \
                 [95.0 + i * 0.5 for i in range(1, 150)]
        cm = compute_crash_metrics(prices, trigger_tick=50)
        assert cm["max_drawdown_pct"] > 4.0, f"Expected > 4% drawdown, got {cm['max_drawdown_pct']}"
        assert cm["recovery_half_life"] < 200, f"Expected half_life < 200"
        print(f"  [PASS] Test 2: crash metrics: "
              f"drawdown={cm['max_drawdown_pct']:.2f}%, "
              f"half_life={cm['recovery_half_life']}")
    except AssertionError as e:
        print(f"  [FAIL] Test 2: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 3: compute_covar / llm_action_correlation
    # ------------------------------------------------------------------
    try:
        # Correlated actions: all agents sell simultaneously
        corr_mat = np.array([[-1, -1, -1]] * 50, dtype=np.float64)  # perfect correlation
        c = compute_covar(corr_mat)
        # For constant columns, corrcoef returns NaN
        # Use weakly correlated data instead
        rng = np.random.default_rng(42)
        action_mat = rng.choice([-1, 0, 1], size=(100, 5))
        # Make them weakly correlated
        for i in range(1, 5):
            action_mat[:, i] = action_mat[:, 0]  # perfect correlation
        c = compute_covar(action_mat)
        assert abs(c - 1.0) < 0.01, f"Expected corr ~1.0 for identical columns, got {c}"
        print(f"  [PASS] Test 3: compute_covar = {c:.4f}")
    except AssertionError as e:
        print(f"  [FAIL] Test 3: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 4: rolling_realized_volatility
    # ------------------------------------------------------------------
    try:
        prices = list(np.cumsum(np.random.default_rng(42).normal(0, 0.01, 200)) + 100.0)
        vol = rolling_realized_volatility(prices, window=20)
        finite_vals = vol[np.isfinite(vol)]
        assert len(finite_vals) > 100, f"Expected > 100 finite values, got {len(finite_vals)}"
        mean_v = float(np.mean(finite_vals))
        assert mean_v > 0, f"Expected positive vol, got {mean_v}"
        print(f"  [PASS] Test 4: rolling vol, {len(finite_vals)} finite values, "
              f"mean={mean_v:.6f}")
    except AssertionError as e:
        print(f"  [FAIL] Test 4: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 5: absorption_ratio
    # ------------------------------------------------------------------
    try:
        rng = np.random.default_rng(42)
        # Random depth matrix with some structure
        depth = rng.poisson(lam=10, size=(200, 20)).astype(np.float64)
        ar = compute_absorption_ratio(depth, n_components=5)
        assert 0.0 < ar <= 1.0, f"Expected AR in (0, 1], got {ar}"
        print(f"  [PASS] Test 5: absorption_ratio = {ar:.4f}")
    except AssertionError as e:
        print(f"  [FAIL] Test 5: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 6: edge case -- too few data / zero OFI
    # ------------------------------------------------------------------
    try:
        # Empty trade log with enough prices to bypass n<3 guard
        kl_empty = compute_kyle_lambda([], [100.0, 100.1, 100.05, 100.02])
        assert kl_empty == 0.0, f"Expected 0.0 for empty trade log (zero OFI), got {kl_empty}"
        # Too few rows for PCA
        ar_short = compute_absorption_ratio(np.zeros((3, 10)), n_components=5)
        assert np.isnan(ar_short), f"Expected NaN for 3 rows, got {ar_short}"
        # Too few prices for kyle
        kl_tiny = compute_kyle_lambda([], [100.0])
        assert np.isnan(kl_tiny), f"Expected NaN for 1 price, got {kl_tiny}"
        print(f"  [PASS] Test 6: edge cases handled (zero OFI, short depth, tiny prices)")
    except AssertionError as e:
        print(f"  [FAIL] Test 6: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 7: ci_95
    # ------------------------------------------------------------------
    try:
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        lo, hi = ci_95(s)
        assert lo < 3.0 < hi, f"Expected 3.0 in CI [{lo}, {hi}]"
        print(f"  [PASS] Test 7: ci_95([1..5]) = [{lo:.2f}, {hi:.2f}]")
    except AssertionError as e:
        print(f"  [FAIL] Test 7: {e}")
        errors += 1

    if errors == 0:
        print("\n=== ALL TESTS PASSED ===")
        sys.exit(0)
    else:
        print(f"\n=== {errors} TEST(S) FAILED ===")
        sys.exit(1)
