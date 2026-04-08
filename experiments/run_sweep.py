"""
run_sweep -- Main Monte Carlo parameter sweep runner.
Part of: Multi-Agent GenAI Flash Crash Study (Financial Innovation, 2025)
Hardware: i9-11950H . RTX A2000 4 GB . 32 GB RAM
Run with: py experiments/run_sweep.py [--workers 6] [--mock]
"""
from __future__ import annotations

import os
import sys
import argparse
import copy
import logging
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import yaml
from tqdm import tqdm

# Ensure project root on sys.path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ===================================================================
# Logging
# ===================================================================
def configure_logging(log_file: str | None = None) -> None:
    """Set up root logger with console + optional file handler."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
        handlers=handlers,
    )


# ===================================================================
# Worker function (runs in a separate process)
# ===================================================================
def run_one(
    config: dict,
    scenario_name: str,
    run_id: int,
    seed: int,
    use_mock: bool,
    raw_dir: str,
) -> dict:
    """
    Execute a single simulation run.

    IMPLEMENTATION NOTE (Option B per Cell 7 spec):
      Each worker initialises its own API client from environment
      variables.  API clients are NOT fork-safe, so we cannot share
      them across processes.  This is more realistic and tests real
      API load patterns.

    Args:
        config: Full experiment config dict.
        scenario_name: Which stress scenario to arm.
        run_id: Monte Carlo replication index.
        seed: Random seed for reproducibility.
        use_mock: If True, use MockLLMClient instead of real API.
        raw_dir: Directory to write the per-run parquet file.

    Returns:
        Flat metrics dict (one row of results DataFrame).
    """
    # Thread limits (redundant but safe for forked workers)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

    from src.agents import MockLLMClient, build_api_clients, reset_global_cost
    from src.abm import FlashCrashModel
    from src.metrics import compute_all_metrics

    # Reset per-run cost counter (prevents accumulation across runs
    # in the same worker process hitting the $60 ceiling)
    reset_global_cost()

    # --- Build API clients (Option B) ---
    if use_mock:
        api_clients = {"nvidia": MockLLMClient(), "openai": MockLLMClient()}
    else:
        api_clients = build_api_clients()

    # --- Run ---
    model = FlashCrashModel(config, api_clients, run_id=run_id, seed=seed)
    n_ticks = config["simulation"]["n_ticks"]
    model.run(n_ticks=n_ticks, scenario_name=scenario_name)

    # --- Compute metrics ---
    metrics = compute_all_metrics(model)
    metrics["seed"] = seed
    metrics["wall_time_s"] = 0.0  # placeholder; updated by caller

    # --- Save per-run parquet ---
    h = config["agents"]["llm_homogeneity"]
    f = config["agents"]["llm_fraction"]
    fname = f"homog{h:.1f}_frac{f:.2f}_scenario{scenario_name}_run{run_id}.parquet"
    out_path = os.path.join(raw_dir, fname)
    pd.DataFrame([metrics]).to_parquet(out_path, engine="pyarrow")

    return metrics


# ===================================================================
# Main sweep
# ===================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monte Carlo parameter sweep for flash crash ABM.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "experiment_config.yaml"),
        help="Path to experiment config YAML.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Max parallel workers (default: 6 to leave 2 cores free).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use MockLLMClient (zero API cost) for testing.",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=str(PROJECT_ROOT / "results" / "sweep_log.txt"),
        help="Path for log file.",
    )
    args = parser.parse_args()

    configure_logging(args.log_file)
    logger = logging.getLogger("run_sweep")

    # --- Load config ---
    with open(args.config, "r") as fh:
        base_config = yaml.safe_load(fh)

    # --- Directories ---
    results_dir = PROJECT_ROOT / "results"
    raw_dir = results_dir / "raw"
    figures_dir = results_dir / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # --- Sweep parameters ---
    sweep = base_config["sweep"]
    homog_values = sweep["llm_homogeneity_values"]
    frac_values = sweep["llm_fraction_values"]
    scenarios = sweep["scenarios"]
    n_mc = base_config["simulation"]["n_mc_runs"]
    seed_base = base_config["simulation"]["seed_base"]

    total_runs = len(homog_values) * len(frac_values) * len(scenarios) * n_mc
    logger.info(
        "Starting sweep: %d homog x %d frac x %d scenarios x %d MC = %d total runs",
        len(homog_values), len(frac_values), len(scenarios), n_mc, total_runs,
    )
    logger.info("Workers: %d | Mock: %s", args.workers, args.mock)

    # --- Pre-run cost estimate (real API only) ---
    if not args.mock:
        from src.agents import estimate_sweep_cost
        n_llm_per_run = int(
            base_config["simulation"]["n_agents"]
            * base_config["agents"]["llm_fraction"]
        )
        estimate_sweep_cost(
            n_llm_agents=n_llm_per_run,
            n_ticks=base_config["simulation"]["n_ticks"],
            n_mc_runs=total_runs,
            nvidia_fraction=base_config["agents"]["llm_homogeneity"],
        )

    # --- Build job list ---
    jobs: list[dict] = []
    for h in homog_values:
        for f in frac_values:
            for s in scenarios:
                for mc in range(n_mc):
                    cfg = copy.deepcopy(base_config)
                    cfg["agents"]["llm_homogeneity"] = h
                    cfg["agents"]["llm_fraction"] = f
                    seed = seed_base + mc + int(h * 1000) + int(f * 100)
                    jobs.append({
                        "config": cfg,
                        "scenario_name": s,
                        "run_id": mc,
                        "seed": seed,
                        "use_mock": args.mock,
                        "raw_dir": str(raw_dir),
                    })

    # --- Execute parallel sweep ---
    all_metrics: list[dict] = []
    t_sweep_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, **job): job for job in jobs
        }

        with tqdm(total=total_runs, desc="Sweep", unit="run") as pbar:
            for future in as_completed(futures):
                try:
                    t0 = time.perf_counter()
                    metrics = future.result()
                    metrics["wall_time_s"] = round(
                        time.perf_counter() - t0, 2
                    )
                    all_metrics.append(metrics)
                except Exception as e:
                    job = futures[future]
                    logger.error(
                        "Run FAILED: h=%.1f f=%.2f s=%s r=%d: %s",
                        job["config"]["agents"]["llm_homogeneity"],
                        job["config"]["agents"]["llm_fraction"],
                        job["scenario_name"],
                        job["run_id"],
                        e,
                    )
                pbar.update(1)

    total_wall = time.perf_counter() - t_sweep_start

    # --- Aggregate results ---
    if all_metrics:
        master_df = pd.DataFrame(all_metrics)
        master_path = results_dir / "master_results.parquet"
        master_df.to_parquet(master_path, engine="pyarrow")
        logger.info("Master results saved to %s (%d rows)", master_path, len(master_df))

        # --- Summary ---
        total_cost = master_df["total_api_cost_usd"].sum()
        print(f"\n{'='*60}")
        print(f"  SWEEP COMPLETE")
        print(f"{'='*60}")
        print(f"  Total runs:      {len(all_metrics)} / {total_runs}")
        print(f"  Total wall time: {total_wall:.1f} s ({total_wall/60:.1f} min)")
        print(f"  Total API cost:  ${total_cost:.4f}")
        print(f"  Master parquet:  {master_path}")
        print(f"{'='*60}")

        # Top-3 highest n* conditions
        if "hawkes_n_star_post" in master_df.columns:
            top3 = master_df.nlargest(3, "hawkes_n_star_post")
            print(f"\n  Top-3 highest n* (post-stress):")
            for i, (_, row) in enumerate(top3.iterrows(), 1):
                print(
                    f"    {i}. n*={row['hawkes_n_star_post']:.4f}  "
                    f"H={row['llm_homogeneity']:.1f}  "
                    f"f={row['llm_fraction']:.2f}  "
                    f"scenario={row['scenario_name']}  "
                    f"drawdown={row['max_drawdown_pct']:.2f}%"
                )
        print()
    else:
        logger.error("No results collected. Check logs for errors.")


if __name__ == "__main__":
    main()
