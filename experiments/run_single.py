"""
run_single -- Single-run debugger for the flash crash ABM.
Part of: Multi-Agent GenAI Flash Crash Study (Financial Innovation, 2025)
Hardware: i9-11950H . RTX A2000 4 GB . 32 GB RAM
Run with: py experiments/run_single.py --homogeneity 0.8 --scenario news_shock
"""
from __future__ import annotations

import os
import sys
import argparse
import logging
import pathlib
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

# Ensure project root on sys.path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ===================================================================
# Logging
# ===================================================================
def configure_logging() -> None:
    """Set up root logger for single-run debugging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
    )


# ===================================================================
# 6-panel diagnostic figure
# ===================================================================
def plot_diagnostics(
    model: "FlashCrashModel",
    metrics: dict,
    save_path: str,
) -> None:
    """
    Generate a 6-panel diagnostic figure for a single simulation run.

    Panel 1: Mid-price over time with trigger annotation.
    Panel 2: Spread over time.
    Panel 3: Depth imbalance over time.
    Panel 4: Rolling realized volatility.
    Panel 5: Cumulative trade count.
    Panel 6: Stress signal over time.
    """
    from src.metrics import rolling_realized_volatility

    mid = model.lob.mid_price_history
    spread = model.lob.spread_history
    di = model.lob.depth_imbalance_history
    n = len(mid)
    ticks = np.arange(1, n + 1)

    trigger_tick = 400
    if model.active_scenario is not None:
        trigger_tick = getattr(model.active_scenario, "trigger_tick", 400)

    fig, axes = plt.subplots(3, 2, figsize=(16, 12), constrained_layout=True)
    fig.suptitle(
        f"Single Run Diagnostics | H={metrics.get('llm_homogeneity', '?')} | "
        f"Scenario={metrics.get('scenario_name', '?')} | "
        f"n*_post={metrics.get('hawkes_n_star_post', 0):.4f}",
        fontsize=14, fontweight="bold",
    )

    # Panel 1: Mid-price
    ax = axes[0, 0]
    ax.plot(ticks, mid, linewidth=0.7, color="#2563EB")
    ax.axvline(x=trigger_tick, color="#DC2626", linestyle="--", linewidth=0.8,
               label=f"Trigger (tick {trigger_tick})")
    ax.set_ylabel("Mid Price")
    ax.set_title("Panel A: Mid-Price")
    ax.legend(fontsize=8)

    # Panel 2: Spread
    ax = axes[0, 1]
    ax.plot(ticks, spread, linewidth=0.5, color="#059669")
    ax.axvline(x=trigger_tick, color="#DC2626", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Spread")
    ax.set_title("Panel B: Bid-Ask Spread")

    # Panel 3: Depth imbalance
    ax = axes[1, 0]
    ax.plot(ticks, di, linewidth=0.5, color="#7C3AED")
    ax.axhline(y=0, color="gray", linewidth=0.3)
    ax.axvline(x=trigger_tick, color="#DC2626", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Depth Imbalance")
    ax.set_title("Panel C: Order Book Imbalance")

    # Panel 4: Rolling volatility
    ax = axes[1, 1]
    vol = rolling_realized_volatility(mid, window=20)
    vol_ticks = np.arange(1, len(vol) + 1)
    ax.plot(vol_ticks, vol, linewidth=0.5, color="#D97706")
    ax.axvline(x=trigger_tick, color="#DC2626", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Realized Vol")
    ax.set_title("Panel D: Rolling Volatility (20-tick)")

    # Panel 5: Cumulative trades
    ax = axes[2, 0]
    cum_trades = np.zeros(n)
    for t in model.lob.trade_log:
        idx = t["tick"] - 1
        if 0 <= idx < n:
            cum_trades[idx] += 1
    cum_trades = np.cumsum(cum_trades)
    ax.plot(ticks, cum_trades, linewidth=0.7, color="#0891B2")
    ax.axvline(x=trigger_tick, color="#DC2626", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Tick")
    ax.set_ylabel("Cumulative Trades")
    ax.set_title("Panel E: Trade Accumulation")

    # Panel 6: Stress signal
    ax = axes[2, 1]
    model_df = model.datacollector.get_model_vars_dataframe()
    if "StressSignal" in model_df.columns:
        ax.plot(
            np.arange(1, len(model_df) + 1),
            model_df["StressSignal"].values,
            linewidth=0.8, color="#DC2626",
        )
    ax.axvline(x=trigger_tick, color="#DC2626", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Tick")
    ax.set_ylabel("Stress Signal")
    ax.set_title("Panel F: Market Stress Signal")

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Diagnostic figure saved to: {save_path}")


# ===================================================================
# Main
# ===================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a single simulation for debugging and parameter tuning.",
    )
    parser.add_argument("--homogeneity", type=float, default=0.8,
                        help="LLM homogeneity parameter (0.0-1.0).")
    parser.add_argument("--llm-fraction", type=float, default=0.30,
                        help="Fraction of LLM agents (0.0-1.0).")
    parser.add_argument("--scenario", type=str, default="news_shock",
                        choices=["liquidity_gap", "fat_finger", "news_shock"],
                        help="Which stress scenario to inject.")
    parser.add_argument("--n-ticks", type=int, default=500,
                        help="Number of simulation ticks.")
    parser.add_argument("--n-agents", type=int, default=None,
                        help="Override n_agents from config.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed.")
    parser.add_argument("--mock", action="store_true",
                        help="Use MockLLMClient (zero API cost).")
    parser.add_argument("--config", type=str,
                        default=str(PROJECT_ROOT / "config" / "experiment_config.yaml"),
                        help="Path to config YAML.")
    args = parser.parse_args()

    configure_logging()
    logger = logging.getLogger("run_single")

    # --- Load config ---
    with open(args.config, "r") as fh:
        config = yaml.safe_load(fh)

    # Override params from CLI
    config["agents"]["llm_homogeneity"] = args.homogeneity
    config["agents"]["llm_fraction"] = args.llm_fraction
    config["simulation"]["n_ticks"] = args.n_ticks
    if args.n_agents is not None:
        config["simulation"]["n_agents"] = args.n_agents

    # --- Build API clients ---
    from src.agents import MockLLMClient

    if args.mock:
        api_clients = {"nvidia": MockLLMClient(), "openai": MockLLMClient()}
        logger.info("Using MockLLMClient (zero API cost).")
    else:
        from src.agents import build_api_clients
        api_clients = build_api_clients()

    # --- Run ---
    from src.abm import FlashCrashModel
    from src.metrics import compute_all_metrics

    logger.info(
        "Starting single run: H=%.2f, f=%.2f, scenario=%s, "
        "n_ticks=%d, n_agents=%d, seed=%d",
        args.homogeneity, args.llm_fraction, args.scenario,
        args.n_ticks, config["simulation"]["n_agents"], args.seed,
    )

    t0 = time.perf_counter()
    model = FlashCrashModel(config, api_clients, run_id=0, seed=args.seed)
    model.run(n_ticks=args.n_ticks, scenario_name=args.scenario)
    wall_time = time.perf_counter() - t0

    # --- Compute metrics ---
    metrics = compute_all_metrics(model)
    metrics["seed"] = args.seed
    metrics["wall_time_s"] = round(wall_time, 2)

    # --- Output directories ---
    results_dir = PROJECT_ROOT / "results"
    raw_dir = results_dir / "raw"
    figures_dir = results_dir / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # --- Save parquet ---
    pq_path = raw_dir / (
        f"single_H{args.homogeneity:.1f}_f{args.llm_fraction:.2f}"
        f"_{args.scenario}_seed{args.seed}.parquet"
    )
    pd.DataFrame([metrics]).to_parquet(str(pq_path), engine="pyarrow")
    print(f"  Parquet saved to: {pq_path}")

    # --- Save 6-panel diagnostic figure ---
    fig_path = figures_dir / (
        f"diag_H{args.homogeneity:.1f}_f{args.llm_fraction:.2f}"
        f"_{args.scenario}_seed{args.seed}.png"
    )
    plot_diagnostics(model, metrics, str(fig_path))

    # --- Print summary table ---
    print(f"\n{'='*60}")
    print(f"  SINGLE RUN RESULTS")
    print(f"{'='*60}")
    for key, val in metrics.items():
        if isinstance(val, float):
            print(f"  {key:<35s}  {val:.6f}")
        else:
            print(f"  {key:<35s}  {val}")
    print(f"{'='*60}")
    print(f"  Wall time: {wall_time:.2f} s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
