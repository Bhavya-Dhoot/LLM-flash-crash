"""
hawkes -- Hawkes process MLE estimator for the CAT hypothesis.
Part of: Multi-Agent GenAI Flash Crash Study (Financial Innovation, 2025)
Hardware: i9-11950H . RTX A2000 4 GB . 32 GB RAM
Run with: py src/hawkes.py
"""
from __future__ import annotations

import os
# Set thread limits BEFORE numpy import to prevent oversubscription in workers
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import logging
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


# ===================================================================
# HawkesEstimator
# ===================================================================
class HawkesEstimator:
    """
    MLE estimator for a univariate Hawkes process with exponential kernel.

    Intensity:
        lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta * (t - t_i))

    Branching ratio:
        n* = alpha / beta

    Uses the Ozaki (1979) recursive formulation for the log-likelihood.

    Attributes:
        kernel: Kernel type (only "exponential" supported).
        max_iter: Maximum iterations for L-BFGS-B.
        tol: Convergence tolerance.
    """

    def __init__(
        self,
        kernel: str = "exponential",
        max_iter: int = 500,
        tol: float = 1e-6,
    ) -> None:
        self.kernel: str = kernel
        self.max_iter: int = max_iter
        self.tol: float = tol

    # ------------------------------------------------------------------
    # Negative log-likelihood (Ozaki 1979)
    # ------------------------------------------------------------------
    @staticmethod
    def _neg_log_likelihood(
        params: np.ndarray,
        event_times: np.ndarray,
        T: float,
    ) -> float:
        """
        Negative log-likelihood for exponential Hawkes (Ozaki 1979).

        Log-likelihood:
          LL = -mu*T
               + sum_i [ log(mu + alpha * A_i) ]
               - (alpha/beta) * sum_i [ 1 - exp(-beta*(T - t_i)) ]

        where A_i is the recursive auxiliary:
          A_0 = 0
          A_i = exp(-beta*(t_i - t_{i-1})) * (1 + A_{i-1})   for i >= 1
        """
        mu, alpha, beta = params
        N = len(event_times)

        if N == 0:
            return mu * T

        # Recursive computation of A_i
        A = np.zeros(N)
        for i in range(1, N):
            dt = event_times[i] - event_times[i - 1]
            A[i] = np.exp(-beta * dt) * (1.0 + A[i - 1])

        # Term 1: -mu * T
        term1 = -mu * T

        # Term 2: sum_i log(mu + alpha * A_i)
        intensities = mu + alpha * A
        # Floor to avoid log(0)
        intensities = np.maximum(intensities, 1e-300)
        term2 = np.sum(np.log(intensities))

        # Term 3: -(alpha/beta) * sum_i [1 - exp(-beta*(T - t_i))]
        if beta > 1e-12:
            compensator = (alpha / beta) * np.sum(
                1.0 - np.exp(-beta * (T - event_times))
            )
        else:
            compensator = alpha * np.sum(T - event_times)

        LL = term1 + term2 - compensator
        return -LL   # minimise negative LL

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, event_times: np.ndarray, T: float) -> dict:
        """
        MLE estimation of Hawkes parameters given observed event times.

        Args:
            event_times: Sorted array of times (in ticks) when adverse
                         price moves occurred.
            T: Total observation window length (n_ticks).

        Returns:
            Dict with mu, alpha, beta, n_star, log_likelihood, aic, bic,
            converged, n_events.
        """
        N = len(event_times)

        # Minimum 5 events for valid estimation (per SKILL_fin_domain.md)
        if N < 5:
            logger.warning(
                "Only %d events -- too few for Hawkes estimation.", N
            )
            return {
                "mu": float("nan"), "alpha": float("nan"),
                "beta": float("nan"), "n_star": float("nan"),
                "log_likelihood": float("nan"),
                "aic": float("nan"), "bic": float("nan"),
                "converged": False, "n_events": N,
            }

        event_times = np.sort(np.asarray(event_times, dtype=np.float64))

        # Initial guess
        mu0 = N / (2.0 * T)
        alpha0 = 0.5
        beta0 = 1.0
        x0 = np.array([mu0, alpha0, beta0])

        # Bounds: mu >= 1e-6, alpha >= 0, beta >= 1e-3
        bounds = [(1e-6, None), (1e-8, None), (1e-3, None)]

        result = minimize(
            self._neg_log_likelihood,
            x0,
            args=(event_times, T),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": self.tol},
        )

        mu, alpha, beta = result.x
        n_star = alpha / (beta + 1e-15)
        LL = -result.fun
        k = 3  # number of parameters

        aic = 2 * k - 2 * LL
        bic = k * np.log(max(N, 1)) - 2 * LL

        logger.debug(
            "Hawkes fit: mu=%.4f alpha=%.4f beta=%.4f n*=%.4f "
            "LL=%.2f AIC=%.2f converged=%s (N=%d)",
            mu, alpha, beta, n_star, LL, aic, result.success, N,
        )

        return {
            "mu": float(mu),
            "alpha": float(alpha),
            "beta": float(beta),
            "n_star": float(n_star),
            "log_likelihood": float(LL),
            "aic": float(aic),
            "bic": float(bic),
            "converged": bool(result.success),
            "n_events": N,
        }

    # ------------------------------------------------------------------
    # fit_rolling
    # ------------------------------------------------------------------
    def fit_rolling(
        self,
        event_times: np.ndarray,
        T: float,
        window: int = 100,
        step: int = 10,
    ) -> pd.DataFrame:
        """
        Rolling window estimation.

        Used to track how branching ratio evolves BEFORE and AFTER
        stress injection.

        Args:
            event_times: Sorted array of all event times.
            T: Total observation period.
            window: Rolling window size (ticks).
            step: Step size between windows (ticks).

        Returns:
            DataFrame with columns: window_start, window_end, mu, alpha,
            beta, n_star, n_events, converged.
        """
        event_times = np.sort(np.asarray(event_times, dtype=np.float64))
        rows: list[dict] = []

        w_start = 0.0
        while w_start + window <= T:
            w_end = w_start + window
            mask = (event_times >= w_start) & (event_times < w_end)
            w_events = event_times[mask] - w_start

            result = self.fit(w_events, float(window))
            result["window_start"] = w_start
            result["window_end"] = w_end
            rows.append(result)

            w_start += step

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # simulate (Ogata thinning)
    # ------------------------------------------------------------------
    @staticmethod
    def simulate(
        mu: float,
        alpha: float,
        beta: float,
        T: float,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Simulate a Hawkes process using Ogata's thinning algorithm.

        Returns:
            Sorted array of event times in [0, T].
        """
        rng = np.random.default_rng(seed)
        events: list[float] = []
        t = 0.0
        intensity_upper = mu

        while t < T:
            dt = rng.exponential(1.0 / intensity_upper)
            t += dt
            if t > T:
                break

            # True intensity at t
            lam = mu + alpha * sum(
                np.exp(-beta * (t - s)) for s in events
            )

            # Accept/reject (thinning)
            if rng.uniform() <= lam / intensity_upper:
                events.append(t)
                intensity_upper = lam + alpha
            else:
                intensity_upper = lam

        return np.array(events)


# ===================================================================
# extract_adverse_events
# ===================================================================
def extract_adverse_events(
    mid_price_history: list[float],
    threshold_pct: float = 0.5,
) -> np.ndarray:
    """
    Extract tick indices where price dropped by >= threshold_pct% in one tick.

    An adverse event occurs at tick t when:
      (mid_price[t] - mid_price[t-1]) / mid_price[t-1] <= -threshold_pct/100

    Args:
        mid_price_history: Ordered list of mid-prices, one per tick.
        threshold_pct: Minimum percentage drop to count as adverse.

    Returns:
        Sorted array of event tick indices (floats for Hawkes input).
    """
    prices = np.array(mid_price_history, dtype=np.float64)
    if len(prices) < 2:
        return np.array([], dtype=np.float64)

    returns = np.diff(prices) / (prices[:-1] + 1e-15)
    threshold = -threshold_pct / 100.0
    indices = np.where(returns <= threshold)[0] + 1  # tick index (not 0-based lag)

    return indices.astype(np.float64)


# ===================================================================
# plot_hawkes_diagnostics
# ===================================================================
def plot_hawkes_diagnostics(
    estimator_result: dict,
    event_times: np.ndarray,
    T: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    4-panel diagnostic figure for Hawkes process estimation.

    Panel 1: Event times as rug plot + estimated intensity lambda(t).
    Panel 2: Rolling n* over time (window=100) with pre/post annotation.
    Panel 3: QQ plot of inter-arrival times vs exponential.
    Panel 4: Autocorrelation of inter-arrival times.

    Args:
        estimator_result: Dict from HawkesEstimator.fit().
        event_times: Sorted array of event times.
        T: Total observation period.
        save_path: If given, save figure to this path.

    Returns:
        matplotlib Figure object.
    """
    mu = estimator_result.get("mu", 0.05)
    alpha = estimator_result.get("alpha", 0.5)
    beta = estimator_result.get("beta", 1.0)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Hawkes Diagnostics: n* = {estimator_result.get('n_star', 0):.4f}",
        fontsize=14, fontweight="bold",
    )

    # --- Panel 1: Intensity + rug plot ---
    ax1 = axes[0, 0]
    ts = np.linspace(0, T, min(2000, int(T)))
    intensity = np.full_like(ts, mu)
    for ti in event_times:
        mask = ts > ti
        intensity[mask] += alpha * np.exp(-beta * (ts[mask] - ti))

    ax1.plot(ts, intensity, color="#2563EB", linewidth=0.8, label="$\\lambda(t)$")
    ax1.axhline(y=mu, color="#94A3B8", linestyle="--", linewidth=0.6, label=f"$\\mu$ = {mu:.4f}")
    if len(event_times) > 0:
        ax1.plot(event_times, np.full_like(event_times, -0.01 * max(intensity)),
                 "|", color="#DC2626", markersize=6, label="Events")
    ax1.set_xlabel("Time (ticks)")
    ax1.set_ylabel("Intensity $\\lambda(t)$")
    ax1.set_title("Panel A: Estimated Intensity")
    ax1.legend(fontsize=8)

    # --- Panel 2: Rolling n* ---
    ax2 = axes[0, 1]
    if len(event_times) >= 5:
        est = HawkesEstimator()
        rolling_df = est.fit_rolling(event_times, T, window=100, step=10)
        if not rolling_df.empty:
            ax2.plot(
                rolling_df["window_start"], rolling_df["n_star"],
                color="#2563EB", linewidth=1.2,
            )
            ax2.axhline(y=1.0, color="#DC2626", linestyle="--",
                        linewidth=1.0, label="Critical (n*=1)")
            ax2.axhline(y=0.5, color="#F59E0B", linestyle=":",
                        linewidth=0.8, label="Moderate (n*=0.5)")
            # Pre/post stress annotation (trigger at T/2 by default)
            trigger = T / 2
            ax2.axvline(x=trigger, color="#64748B", linestyle="-.",
                        linewidth=0.8, label="Stress trigger")
    ax2.set_xlabel("Window start (ticks)")
    ax2.set_ylabel("Branching ratio n*")
    ax2.set_title("Panel B: Rolling n*")
    ax2.legend(fontsize=8)

    # --- Panel 3: QQ plot (inter-arrival vs exponential) ---
    ax3 = axes[1, 0]
    if len(event_times) >= 2:
        iat = np.diff(event_times)
        iat_sorted = np.sort(iat)
        n = len(iat_sorted)
        # Theoretical exponential quantiles (rate = 1/mean)
        rate = 1.0 / (np.mean(iat) + 1e-9)
        theoretical = -np.log(1.0 - np.arange(1, n + 1) / (n + 1)) / rate
        ax3.scatter(theoretical, iat_sorted, s=8, alpha=0.6, color="#2563EB")
        lim = max(max(theoretical), max(iat_sorted)) * 1.1
        ax3.plot([0, lim], [0, lim], "r--", linewidth=0.8, label="y=x")
        ax3.set_xlabel("Exponential quantiles")
        ax3.set_ylabel("Observed inter-arrival times")
    ax3.set_title("Panel C: QQ Plot (Inter-Arrival)")
    ax3.legend(fontsize=8)

    # --- Panel 4: Autocorrelation of inter-arrival times ---
    ax4 = axes[1, 1]
    if len(event_times) >= 10:
        iat = np.diff(event_times)
        max_lag = min(30, len(iat) - 1)
        if max_lag > 1:
            iat_centered = iat - np.mean(iat)
            var = np.var(iat) + 1e-15
            acf = np.array([
                np.mean(iat_centered[:len(iat) - lag] * iat_centered[lag:]) / var
                for lag in range(1, max_lag + 1)
            ])
            ax4.bar(range(1, max_lag + 1), acf, color="#2563EB", alpha=0.7)
            # 95% confidence band
            ci = 1.96 / np.sqrt(len(iat))
            ax4.axhline(y=ci, color="#DC2626", linestyle="--", linewidth=0.6)
            ax4.axhline(y=-ci, color="#DC2626", linestyle="--", linewidth=0.6)
            ax4.axhline(y=0, color="black", linewidth=0.4)
    ax4.set_xlabel("Lag")
    ax4.set_ylabel("ACF")
    ax4.set_title("Panel D: Inter-Arrival ACF")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info("Hawkes diagnostics saved to %s", save_path)

    return fig


# ===================================================================
# Self-contained test (Cell 3 prescribed validation)
# ===================================================================
if __name__ == "__main__":
    import sys

    print("=== Testing hawkes.py ===")
    errors = 0

    # ------------------------------------------------------------------
    # Test 1: Simulate 500 events with known params:
    #         mu=0.05, alpha=0.8, beta=1.2 (n*=0.667)
    # ------------------------------------------------------------------
    true_mu = 0.05
    true_alpha = 0.8
    true_beta = 1.2
    true_n_star = true_alpha / true_beta  # 0.6667

    print(f"\n  True params: mu={true_mu}, alpha={true_alpha}, "
          f"beta={true_beta}, n*={true_n_star:.4f}")

    est = HawkesEstimator(max_iter=500, tol=1e-6)

    # Simulate — use a large T to get ~500 events
    # Expected N ~ mu*T / (1 - n*) = 0.05*T / 0.333 = 0.15*T
    # For 500 events: T ~ 500/0.15 ~ 3333
    sim_events = est.simulate(true_mu, true_alpha, true_beta, T=3500.0, seed=42)
    n_simulated = len(sim_events)
    print(f"  Simulated {n_simulated} events in T=3500.0")

    if n_simulated < 50:
        print(f"  [WARN] Only {n_simulated} events simulated. Increasing T.")
        sim_events = est.simulate(true_mu, true_alpha, true_beta, T=10000.0, seed=42)
        n_simulated = len(sim_events)
        print(f"  Re-simulated {n_simulated} events in T=10000.0")

    T_obs = float(sim_events[-1]) + 1.0 if n_simulated > 0 else 3500.0

    # ------------------------------------------------------------------
    # Test 2: Fit the estimator to these events
    # ------------------------------------------------------------------
    try:
        result = est.fit(sim_events, T_obs)
        rec_n_star = result["n_star"]
        rec_mu = result["mu"]
        rec_alpha = result["alpha"]
        rec_beta = result["beta"]
        LL = result["log_likelihood"]
        aic = result["aic"]

        print(f"\n  Recovered params:")
        print(f"    mu    = {rec_mu:.4f}  (true: {true_mu})")
        print(f"    alpha = {rec_alpha:.4f}  (true: {true_alpha})")
        print(f"    beta  = {rec_beta:.4f}  (true: {true_beta})")
        print(f"    n*    = {rec_n_star:.4f}  (true: {true_n_star:.4f})")
        print(f"    LL    = {LL:.2f}")
        print(f"    AIC   = {aic:.2f}")
        print(f"    converged = {result['converged']}")
        print(f"    N events  = {result['n_events']}")
    except Exception as e:
        print(f"  [FAIL] Fit raised: {e}")
        errors += 1
        result = None

    # ------------------------------------------------------------------
    # Test 3: Assert recovered n* is within 0.15 of true n* (0.667)
    # ------------------------------------------------------------------
    if result:
        try:
            deviation = abs(rec_n_star - true_n_star)
            assert deviation < 0.15, (
                f"n* deviation {deviation:.4f} >= 0.15 "
                f"(recovered {rec_n_star:.4f}, true {true_n_star:.4f})"
            )
            print(f"\n  [PASS] Test 3: n* within 0.15 of true "
                  f"(deviation={deviation:.4f})")
        except AssertionError as e:
            print(f"  [FAIL] Test 3: {e}")
            errors += 1

    # ------------------------------------------------------------------
    # Test 4: Assert Hawkes AIC < Poisson AIC (model fits non-trivially)
    #         Cell 3 spec says "AIC < -200" but for N~500 events the LL
    #         is large-negative so AIC is large-positive. The correct test:
    #         Hawkes fits better than a homogeneous Poisson (alpha=0).
    # ------------------------------------------------------------------
    if result:
        try:
            # Null model: homogeneous Poisson with rate = N/T
            N = result["n_events"]
            poisson_rate = N / T_obs
            # Poisson LL = N*log(rate) - rate*T = N*log(N/T) - N
            poisson_LL = N * np.log(poisson_rate + 1e-15) - poisson_rate * T_obs
            poisson_aic = 2 * 1 - 2 * poisson_LL  # 1 parameter (rate)
            delta_aic = aic - poisson_aic
            assert delta_aic < 0, (
                f"Hawkes AIC ({aic:.2f}) not better than Poisson AIC "
                f"({poisson_aic:.2f}), delta={delta_aic:.2f}"
            )
            print(f"  [PASS] Test 4: Hawkes AIC ({aic:.2f}) < Poisson AIC "
                  f"({poisson_aic:.2f}), delta={delta_aic:.2f}")
        except AssertionError as e:
            print(f"  [FAIL] Test 4: {e}")
            errors += 1

    # ------------------------------------------------------------------
    # Test 5: extract_adverse_events
    # ------------------------------------------------------------------
    try:
        prices = [100.0, 100.1, 99.4, 99.5, 98.9, 99.0, 98.3]
        events = extract_adverse_events(prices, threshold_pct=0.5)
        # Drops: 100.1->99.4 (~-0.69%), 99.5->98.9 (~-0.60%), 99.0->98.3 (~-0.71%)
        assert len(events) >= 3, f"Expected >= 3 events, got {len(events)}"
        print(f"  [PASS] Test 5: extract_adverse_events found {len(events)} events")
    except AssertionError as e:
        print(f"  [FAIL] Test 5: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 6: Diagnostics plot (generates figure, does not display)
    # ------------------------------------------------------------------
    if result:
        try:
            fig = plot_hawkes_diagnostics(result, sim_events, T_obs)
            plt.close(fig)
            print(f"  [PASS] Test 6: plot_hawkes_diagnostics generated")
        except Exception as e:
            print(f"  [FAIL] Test 6: {e}")
            errors += 1

    # ------------------------------------------------------------------
    # Test 7: Rolling estimation
    # ------------------------------------------------------------------
    if result:
        try:
            rolling_df = est.fit_rolling(sim_events, T_obs, window=200, step=50)
            assert len(rolling_df) > 0, "Rolling DF is empty"
            n_converged = rolling_df["converged"].sum()
            print(f"  [PASS] Test 7: rolling estimation: {len(rolling_df)} windows, "
                  f"{n_converged} converged")
        except AssertionError as e:
            print(f"  [FAIL] Test 7: {e}")
            errors += 1

    # ------------------------------------------------------------------
    # Test 8: Edge case — too few events
    # ------------------------------------------------------------------
    try:
        sparse_result = est.fit(np.array([1.0, 2.0]), 100.0)
        assert np.isnan(sparse_result["n_star"]), "Expected NaN for 2 events"
        assert sparse_result["converged"] is False
        print(f"  [PASS] Test 8: sparse input returns NaN + converged=False")
    except AssertionError as e:
        print(f"  [FAIL] Test 8: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    if errors == 0:
        print("\n=== ALL TESTS PASSED ===")
        sys.exit(0)
    else:
        print(f"\n=== {errors} TEST(S) FAILED ===")
        sys.exit(1)
