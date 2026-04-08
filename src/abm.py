"""
abm -- Mesa ABM model wiring LOB, agents, Hawkes, stress, and metrics.
Part of: Multi-Agent GenAI Flash Crash Study (Financial Innovation, 2025)
Hardware: i9-11950H . RTX A2000 4 GB . 32 GB RAM
Run with: py src/abm.py
"""
from __future__ import annotations

import os
# Set thread limits BEFORE numpy import to prevent oversubscription in workers
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import logging
import random
from typing import Any

import mesa
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ===================================================================
# Reproducibility helper
# ===================================================================
def set_global_seed(seed: int) -> None:
    """Set all random seeds for full reproducibility across a run."""
    random.seed(seed)
    np.random.seed(seed)
    logger.debug("Global seed set to %d", seed)


# ===================================================================
# FlashCrashModel
# ===================================================================
class FlashCrashModel(mesa.Model):
    """
    Agent-based model for the Computational Asymmetry flash crash study.

    Wires together the LOB, three agent types (ZI, HP, LLM), stress
    injectors, and data collection.

    Attributes:
        config:         Loaded experiment configuration dict.
        lob:            The limit order book instance.
        tick:           Current simulation tick.
        run_id:         Identifier for this MC replication.
        stress_signal:  Market-wide stress signal read by LLM prompts.
    """

    def __init__(
        self,
        config: dict,
        api_clients: dict[str, Any],
        run_id: int = 0,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.run_id = run_id
        self.tick = 0

        # Seed
        if seed is not None:
            set_global_seed(seed)

        # --- 1. Initialize LOB ---
        from src.lob import LimitOrderBook
        self.lob = LimitOrderBook(
            tick_size=config["market"]["tick_size"],
            lot_size=config["market"]["lot_size"],
            lob_depth=config["market"]["lob_depth"],
        )
        self.lob.initialize(initial_price=config["market"]["initial_price"])

        # --- 2. Create agents using Mesa's RandomActivation scheduler ---
        from src.agents import ZeroIntelligenceAgent, HumanProxyAgent, LLMAgent

        self.schedule = mesa.time.RandomActivation(self)

        n_total = config["simulation"]["n_agents"]
        n_llm = int(n_total * config["agents"]["llm_fraction"])
        n_zi  = int(n_total * config["agents"]["zi_fraction"])
        n_hp  = n_total - n_llm - n_zi

        # LLM agents -- split by homogeneity
        n_primary = int(n_llm * config["agents"]["llm_homogeneity"])
        n_alt     = n_llm - n_primary

        # Support both key naming conventions:
        #   Cell 4 spec: {"anthropic": ..., "openai": ...}
        #   SKILL_api_safety: {"nvidia": ..., "openai": ...}
        primary_client = (
            api_clients.get("nvidia")
            or api_clients.get("anthropic")
            or api_clients.get("primary")
        )
        alt_client = (
            api_clients.get("openai")
            or api_clients.get("alt")
            or primary_client
        )

        uid = 0
        for i in range(n_primary):
            agent = LLMAgent(
                unique_id=uid,
                model=self,
                model_name=config["agents"]["llm_model"],
                prompt_template_id=config["agents"]["primary_prompt"],
                api_client=primary_client,
                homogeneity_group="primary",
            )
            self.schedule.add(agent)
            uid += 1

        for i in range(n_alt):
            agent = LLMAgent(
                unique_id=uid,
                model=self,
                model_name=config["agents"].get("llm_model_alt", "gpt-4o-mini"),
                prompt_template_id=config["agents"].get("alt_prompt", "contrarian_v1"),
                api_client=alt_client,
                homogeneity_group="alt",
            )
            self.schedule.add(agent)
            uid += 1

        for i in range(n_zi):
            agent = ZeroIntelligenceAgent(unique_id=uid, model=self)
            self.schedule.add(agent)
            uid += 1

        for i in range(n_hp):
            agent = HumanProxyAgent(unique_id=uid, model=self)
            self.schedule.add(agent)
            uid += 1

        # --- 3. Data collector ---
        self.datacollector = mesa.DataCollector(
            model_reporters={
                "MidPrice": lambda m: m.lob.mid_price(),
                "Spread": lambda m: m.lob.spread(),
                "DepthImbalance": lambda m: m.lob.depth_imbalance(),
                "TradeCount": lambda m: len(
                    [t for t in m.lob.trade_log if t["tick"] == m.tick]
                ),
                "LLMActionCount": lambda m: m._llm_action_count,
                "StressSignal": lambda m: m.stress_signal,
                "TotalAPICost": lambda m: sum(
                    getattr(a, "cost_usd", 0.0) for a in m.schedule.agents
                ),
            },
            agent_reporters={
                "AgentType": lambda a: type(a).__name__,
                "Inventory": lambda a: getattr(a, "inventory", 0),
                "LastAction": lambda a: getattr(a, "last_action", None),
                "HomogeneityGroup": lambda a: getattr(a, "homogeneity_group", None),
            },
        )

        # --- 4. Stress state ---
        self.stress_signal: float = 0.0
        self.active_scenario: Any = None
        self._llm_action_count: int = 0

        # Depth matrix buffer (for absorption ratio)
        self._depth_snapshots: list[np.ndarray] = []

        logger.info(
            "FlashCrashModel init: %d LLM (%d primary, %d alt), %d ZI, %d HP | run_id=%d",
            n_llm, n_primary, n_alt, n_zi, n_hp, run_id,
        )

    # ------------------------------------------------------------------
    def step(self) -> None:
        """One trading tick."""
        self.tick += 1
        self._llm_action_count = 0

        # Inject stress if configured
        if self.active_scenario:
            self.active_scenario.apply(self)

        # All agents act (random order via RandomActivation)
        self.schedule.step()

        # Snapshot LOB
        self.lob.snapshot(self.tick)
        self._depth_snapshots.append(
            self.lob.depth_snapshot_matrix(self.lob.lob_depth)
        )

        # Collect data
        self.datacollector.collect(self)

    # ------------------------------------------------------------------
    def run(
        self,
        n_ticks: int,
        scenario_name: str | None = None,
    ) -> pd.DataFrame:
        """
        Run the full simulation.

        If scenario_name is given, load and arm the stress scenario.
        Returns the model-level DataFrame.
        """
        if scenario_name:
            from src.stress import StressInjector
            self.active_scenario = StressInjector.from_config(
                scenario_name, self.config["stress"]["scenarios"],
            )

        for _ in range(n_ticks):
            self.step()

        return self.datacollector.get_model_vars_dataframe()

    # ------------------------------------------------------------------
    def get_depth_matrix(self) -> np.ndarray:
        """Return the stacked depth snapshots as a 2-D array."""
        if not self._depth_snapshots:
            return np.empty((0, 2 * self.lob.lob_depth))
        return np.vstack(self._depth_snapshots)

    # ------------------------------------------------------------------
    def compute_crash_metrics(self) -> dict:
        """
        Called after run() completes.

        Returns:
            max_drawdown_pct: max peak-to-trough in mid_price during
                [trigger_tick, trigger_tick+200].
            recovery_half_life: ticks to recover 50% of drawdown.
            crash_duration: ticks from trigger to recovery of 95%.
            n_adverse_events: count of ticks with drop > 0.5%.
            hawkes_n_star_pre: branching ratio on [trigger-200, trigger].
            hawkes_n_star_post: branching ratio on [trigger, trigger+200].
            llm_sell_fraction_during_crash: fraction of sell orders from
                LLM agents during crash window.
            correlation_of_llm_actions: Pearson r of simultaneous LLM
                actions (homogeneity proxy).
        """
        from src.agents import LLMAgent
        from src.hawkes import HawkesEstimator, extract_adverse_events

        mid_prices = self.lob.mid_price_history
        trade_log = self.lob.trade_log
        n_ticks = len(mid_prices)

        # Resolve trigger tick from active scenario
        trigger_tick = 400
        if self.active_scenario is not None:
            trigger_tick = getattr(self.active_scenario, "trigger_tick", 400)
        trigger_tick = min(trigger_tick, max(0, n_ticks - 1))

        # --- Crash metrics (drawdown, recovery) ---
        crash_window = 200
        window_prices = np.array(
            mid_prices[trigger_tick: trigger_tick + crash_window]
        )
        pre_price = float(mid_prices[trigger_tick]) if trigger_tick < n_ticks else 100.0

        if len(window_prices) == 0:
            max_drawdown_pct = float("nan")
            trough_tick = trigger_tick
            recovery_half_life = crash_window
            crash_duration = crash_window
            trough_price = pre_price
        else:
            trough_idx = int(np.argmin(window_prices))
            trough_price = float(window_prices[trough_idx])
            max_drawdown_pct = round(
                (pre_price - trough_price) / (pre_price + 1e-9) * 100.0, 4
            )
            trough_tick = trigger_tick + trough_idx

            # 50% recovery (half-life)
            target_50 = pre_price - 0.50 * (pre_price - trough_price)
            idx_50 = np.where(window_prices[trough_idx:] >= target_50)[0]
            recovery_half_life = int(idx_50[0]) if len(idx_50) > 0 else crash_window

            # 95% recovery (crash duration)
            target_95 = pre_price - 0.05 * (pre_price - trough_price)
            idx_95 = np.where(window_prices[trough_idx:] >= target_95)[0]
            crash_duration = int(idx_95[0]) if len(idx_95) > 0 else crash_window

        # --- Adverse events ---
        all_events = extract_adverse_events(mid_prices)
        n_adverse_events = len(all_events)

        # --- Hawkes n* pre/post ---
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

        # --- LLM sell fraction during crash ---
        llm_agents = [
            a for a in self.schedule.agents if isinstance(a, LLMAgent)
        ]
        llm_ids = {a.unique_id for a in llm_agents}

        crash_start = trigger_tick
        crash_end = min(trigger_tick + crash_window, n_ticks)
        crash_trades = [
            t for t in trade_log
            if crash_start <= t["tick"] < crash_end
        ]
        crash_sells = [
            t for t in crash_trades
            if t.get("side") in ("sell", "sell_market", "sell_limit")
        ]
        llm_sells = [
            t for t in crash_sells
            if t["aggressor_id"] in llm_ids
        ]

        total_sell_count = len(crash_sells) if crash_sells else 1
        llm_sell_fraction = len(llm_sells) / total_sell_count

        # --- Correlation of LLM actions ---
        if llm_agents and len(llm_agents[0].action_history) > 0:
            max_len = max(len(a.action_history) for a in llm_agents)
            action_mat = np.zeros((max_len, len(llm_agents)), dtype=np.float64)
            for j, a in enumerate(llm_agents):
                action_mat[:len(a.action_history), j] = a.action_history

            post_start = min(trigger_tick, max_len)
            post_end = min(trigger_tick + crash_window, max_len)
            window_mat = action_mat[post_start:post_end, :]

            if window_mat.shape[0] >= 2 and window_mat.shape[1] >= 2:
                corr_matrix = np.corrcoef(window_mat.T)
                n_agents = corr_matrix.shape[0]
                upper_idx = np.triu_indices(n_agents, k=1)
                pairwise = corr_matrix[upper_idx]
                finite_vals = pairwise[np.isfinite(pairwise)]
                correlation_of_llm_actions = (
                    float(np.mean(finite_vals)) if len(finite_vals) > 0
                    else float("nan")
                )
            else:
                correlation_of_llm_actions = float("nan")
        else:
            correlation_of_llm_actions = float("nan")

        # --- API cost ---
        total_api_cost = sum(
            getattr(a, "cost_usd", 0.0) for a in self.schedule.agents
        )

        return {
            "run_id": self.run_id,
            "scenario_name": (
                type(self.active_scenario).__name__
                if self.active_scenario else "none"
            ),
            "llm_homogeneity": self.config["agents"].get("llm_homogeneity", 0.0),
            "llm_fraction": self.config["agents"]["llm_fraction"],
            "n_ticks": n_ticks,
            "n_trades": len(trade_log),
            "final_mid_price": mid_prices[-1] if mid_prices else float("nan"),
            # Crash
            "max_drawdown_pct": max_drawdown_pct,
            "trough_tick": trough_tick,
            "recovery_half_life": recovery_half_life,
            "crash_duration": crash_duration,
            "pre_crash_price": pre_price,
            "trough_price": trough_price,
            # Adverse events
            "n_adverse_events": n_adverse_events,
            # Hawkes
            "hawkes_n_star_pre": pre_result["n_star"],
            "hawkes_n_star_post": post_result["n_star"],
            "hawkes_mu_post": post_result["mu"],
            "hawkes_alpha_post": post_result["alpha"],
            "hawkes_beta_post": post_result["beta"],
            "hawkes_converged_post": post_result["converged"],
            "n_adverse_events_pre": pre_result["n_events"],
            "n_adverse_events_post": post_result["n_events"],
            # LLM behaviour during crash
            "llm_sell_fraction_during_crash": round(llm_sell_fraction, 4),
            "correlation_of_llm_actions": correlation_of_llm_actions,
            # Cost
            "total_api_cost_usd": total_api_cost,
        }


# ===================================================================
# Self-contained test
# ===================================================================
if __name__ == "__main__":
    import sys

    # Ensure src is importable
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from src.agents import MockLLMClient

    print("=== Testing abm.py ===")
    errors = 0

    # Minimal config for a quick test
    test_config = {
        "simulation": {"n_agents": 30, "n_ticks": 50, "seed_base": 42},
        "market": {
            "initial_price": 100.0, "tick_size": 0.01,
            "lot_size": 100, "lob_depth": 10,
        },
        "agents": {
            "llm_fraction": 0.30,
            "zi_fraction": 0.40,
            "human_proxy_fraction": 0.30,
            "llm_homogeneity": 0.80,
            "llm_model": "google/gemma-3-27b-it",
            "llm_model_alt": "gpt-4o-mini",
            "primary_prompt": "momentum_aware_v1",
            "alt_prompt": "contrarian_v1",
        },
        "stress": {
            "scenarios": [
                {"name": "news_shock", "trigger_tick": 25,
                 "sentiment_signal": -0.90},
            ],
        },
        "hawkes": {"kernel": "exponential", "max_iter": 500, "tol": 1e-6},
    }

    mock_clients = {"nvidia": MockLLMClient(), "openai": MockLLMClient()}

    # Test 1: model runs without crashing
    try:
        model = FlashCrashModel(test_config, mock_clients, run_id=0, seed=42)
        df = model.run(n_ticks=50, scenario_name="news_shock")
        assert len(df) == 50, f"Expected 50 rows, got {len(df)}"
        print(f"  [PASS] Test 1: model ran 50 ticks, DataFrame has {len(df)} rows")
    except Exception as e:
        print(f"  [FAIL] Test 1: {e}")
        errors += 1

    # Test 2: mid-price is reasonable
    try:
        mid_prices = model.lob.mid_price_history
        assert len(mid_prices) == 50, f"Expected 50 prices, got {len(mid_prices)}"
        final = mid_prices[-1]
        assert 85.0 <= final <= 115.0, f"Price outside [85, 115]: {final}"
        print(f"  [PASS] Test 2: final mid_price = {final:.4f}")
    except AssertionError as e:
        print(f"  [FAIL] Test 2: {e}")
        errors += 1

    # Test 3: trades were generated
    try:
        n_trades = len(model.lob.trade_log)
        assert n_trades >= 10, f"Expected >= 10 trades, got {n_trades}"
        print(f"  [PASS] Test 3: {n_trades} trades executed")
    except AssertionError as e:
        print(f"  [FAIL] Test 3: {e}")
        errors += 1

    # Test 4: stress signal was injected and decayed
    try:
        stress_series = df["StressSignal"].values
        peak_stress = max(stress_series)
        assert peak_stress > 0.5, f"Expected peak stress > 0.5, got {peak_stress}"
        final_stress = stress_series[-1]
        assert final_stress < peak_stress, "Stress should have decayed"
        print(f"  [PASS] Test 4: peak stress={peak_stress:.3f}, "
              f"final={final_stress:.3f}")
    except AssertionError as e:
        print(f"  [FAIL] Test 4: {e}")
        errors += 1

    # Test 5: depth matrix has right shape
    try:
        dm = model.get_depth_matrix()
        assert dm.shape[0] == 50, f"Expected 50 rows, got {dm.shape[0]}"
        assert dm.shape[1] == 20, f"Expected 20 cols, got {dm.shape[1]}"
        print(f"  [PASS] Test 5: depth matrix shape = {dm.shape}")
    except AssertionError as e:
        print(f"  [FAIL] Test 5: {e}")
        errors += 1

    # Test 6: compute_crash_metrics returns all prescribed fields
    try:
        metrics = model.compute_crash_metrics()
        required_fields = [
            "max_drawdown_pct", "recovery_half_life", "crash_duration",
            "n_adverse_events", "hawkes_n_star_pre", "hawkes_n_star_post",
            "llm_sell_fraction_during_crash", "correlation_of_llm_actions",
        ]
        for field in required_fields:
            assert field in metrics, f"Missing field: {field}"
        print(f"  [PASS] Test 6: compute_crash_metrics has all {len(required_fields)} "
              f"prescribed fields")
        print(f"         drawdown={metrics['max_drawdown_pct']}, "
              f"n*_pre={metrics['hawkes_n_star_pre']}, "
              f"n*_post={metrics['hawkes_n_star_post']}")
    except AssertionError as e:
        print(f"  [FAIL] Test 6: {e}")
        errors += 1

    if errors == 0:
        print("\n=== ALL TESTS PASSED ===")
        sys.exit(0)
    else:
        print(f"\n=== {errors} TEST(S) FAILED ===")
        sys.exit(1)
