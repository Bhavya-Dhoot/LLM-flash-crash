"""
stress -- Stress scenario injectors for the flash crash ABM.
Part of: Multi-Agent GenAI Flash Crash Study (Financial Innovation, 2025)
Hardware: i9-11950H . RTX A2000 4 GB . 32 GB RAM
Run with: py src/stress.py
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

logger = logging.getLogger(__name__)

# Synthetic agent ID for stress-injected orders (fat finger)
STRESS_AGENT_ID = -999


# ===================================================================
# Base class
# ===================================================================
class StressInjector:
    """
    Base class for stress scenario injectors.

    Each subclass implements ``apply()`` which is called every tick.
    The injection fires only when ``model.tick == trigger_tick``
    (one-shot trigger with optional ongoing decay effects).

    Attributes:
        trigger_tick: The tick at which the stress event fires.
    """

    trigger_tick: int = 400

    @staticmethod
    def from_config(
        scenario_name: str,
        scenarios_config: list[dict],
    ) -> "StressInjector":
        """
        Factory: load the right subclass by scenario name.

        Args:
            scenario_name: One of ``"liquidity_gap"``, ``"fat_finger"``,
                           ``"news_shock"``.
            scenarios_config: The ``stress.scenarios`` list from the config.

        Returns:
            Configured StressInjector subclass instance.

        Raises:
            ValueError: If scenario_name is not found.
        """
        registry: dict[str, type[StressInjector]] = {
            "liquidity_gap": LiquidityGapScenario,
            "fat_finger":    FatFingerScenario,
            "news_shock":    NewsShockScenario,
        }

        # Find the matching config dict
        cfg: dict = {}
        for s in scenarios_config:
            if s["name"] == scenario_name:
                cfg = s
                break

        if scenario_name not in registry:
            raise ValueError(
                f"Unknown scenario: {scenario_name!r}. "
                f"Available: {list(registry.keys())}"
            )

        cls = registry[scenario_name]
        return cls(cfg)

    def __init__(self, config: dict) -> None:
        self.trigger_tick = int(config.get("trigger_tick", 400))

    def apply(self, model: Any) -> None:
        """Called every tick. Subclasses implement the injection logic."""
        raise NotImplementedError


# ===================================================================
# LiquidityGapScenario
# ===================================================================
class LiquidityGapScenario(StressInjector):
    """
    At trigger_tick: randomly deactivate withdrawal_fraction of ZI agents.

    This removes passive liquidity suddenly, widening the spread and
    increasing price impact of any incoming order -- the classic
    liquidity crisis setup.

    After 100 ticks: reactivate half of withdrawn agents (partial recovery).

    Also sets model.stress_signal = 0.85 at trigger, decaying by 0.005
    per tick.  LLM agents read stress_signal in their prompt, so this
    tests whether they amplify or dampen the shock.
    """

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.withdrawal_fraction: float = config.get(
            "zi_withdrawal_fraction", 0.70
        )
        self._withdrawn_agents: list[Any] = []
        self._fired: bool = False
        self._partially_recovered: bool = False

    def apply(self, model: Any) -> None:
        """
        Tick-by-tick injection logic.

        * trigger_tick: deactivate ZI agents, set stress_signal.
        * trigger_tick + 100: reactivate 50% of withdrawn.
        * Every tick after trigger: decay stress_signal by 0.005.
        """
        from src.agents import ZeroIntelligenceAgent

        tick = model.tick

        # --- Fire once at trigger ---
        if tick == self.trigger_tick and not self._fired:
            self._fired = True

            zi_agents = [
                a for a in model.schedule.agents
                if isinstance(a, ZeroIntelligenceAgent) and a.active
            ]
            n_withdraw = int(len(zi_agents) * self.withdrawal_fraction)
            random.shuffle(zi_agents)
            self._withdrawn_agents = zi_agents[:n_withdraw]

            for agent in self._withdrawn_agents:
                agent.active = False
                model.lob.cancel_orders(agent.unique_id, tick)

            model.stress_signal = 0.85

            logger.info(
                "LiquidityGap fired at tick %d: %d/%d ZI agents withdrawn. "
                "stress_signal=0.85",
                tick, n_withdraw, len(zi_agents) + n_withdraw,
            )

        # --- Partial recovery at trigger + 100 ---
        if (
            tick == self.trigger_tick + 100
            and self._fired
            and not self._partially_recovered
        ):
            self._partially_recovered = True
            n_recover = len(self._withdrawn_agents) // 2
            for agent in self._withdrawn_agents[:n_recover]:
                agent.active = True
            logger.info(
                "LiquidityGap partial recovery at tick %d: %d agents reactivated.",
                tick, n_recover,
            )

        # --- Decay stress_signal ---
        if self._fired and model.stress_signal > 0:
            model.stress_signal = max(0.0, model.stress_signal - 0.005)


# ===================================================================
# FatFingerScenario
# ===================================================================
class FatFingerScenario(StressInjector):
    """
    At trigger_tick: submit a single large market SELL order of size
    shock_size_pct * total_book_bid_volume.

    This is a synthetic fat-finger event.  It walks through multiple bid
    levels, causing a sudden price drop.  Does NOT deactivate any agents
    -- the question is how agents respond to the price dislocation in
    subsequent ticks.
    """

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.shock_size_pct: float = abs(
            config.get("shock_size_pct", -5.0)
        )
        self._fired: bool = False

    def apply(self, model: Any) -> None:
        """Fire a single massive sell order at trigger_tick."""
        tick = model.tick

        if tick == self.trigger_tick and not self._fired:
            self._fired = True

            # Compute total standing bid volume
            total_bid = model.lob.total_bid_volume()
            if total_bid == 0:
                logger.warning("FatFinger: no bid volume to consume at tick %d", tick)
                model.stress_signal = 0.70
                return

            shock_qty = max(1, int(self.shock_size_pct * total_bid / 100.0))

            fills, unfilled = model.lob.submit_market_order(
                STRESS_AGENT_ID, "sell", shock_qty, tick,
            )

            model.stress_signal = 0.70

            filled_qty = sum(f["qty"] for f in fills)
            logger.info(
                "FatFinger fired at tick %d: sell %d lots (%d filled, %d unfilled). "
                "stress_signal=0.70",
                tick, shock_qty, filled_qty, unfilled,
            )

        # --- Decay stress_signal ---
        if self._fired and model.stress_signal > 0:
            model.stress_signal = max(0.0, model.stress_signal - 0.005)


# ===================================================================
# NewsShockScenario
# ===================================================================
class NewsShockScenario(StressInjector):
    """
    At trigger_tick: set model.stress_signal = sentiment_signal.

    This is read by all LLMAgent prompts as an extreme negative sentiment
    signal.  ZI and HP agents are NOT directly affected.

    This isolates the LLM-specific response to a shared information shock.
    This is the PUREST test of Computational Asymmetry Theory:
    if homogeneous LLMs all receive the same signal and produce correlated
    actions, the NewsShock scenario will show the highest n* elevation
    at high homogeneity.

    stress_signal decays by 0.003 per tick back toward 0.
    """

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.sentiment_signal: float = config.get("sentiment_signal", -0.90)
        self._fired: bool = False

    def apply(self, model: Any) -> None:
        """Set stress signal at trigger_tick, then decay."""
        tick = model.tick

        if tick == self.trigger_tick and not self._fired:
            self._fired = True
            model.stress_signal = abs(self.sentiment_signal)

            logger.info(
                "NewsShock fired at tick %d: stress_signal=%.4f "
                "(sentiment=%.2f)",
                tick, model.stress_signal, self.sentiment_signal,
            )

        # --- Decay stress_signal by 0.003 per tick ---
        if self._fired and model.stress_signal > 0:
            model.stress_signal = max(0.0, model.stress_signal - 0.003)


# ===================================================================
# Self-contained test (Cell 5 prescribed tests)
# ===================================================================
if __name__ == "__main__":
    import sys

    print("=== Testing stress.py ===")
    errors = 0

    # --- Shared minimal mock ---
    class _MockAgent:
        def __init__(self, uid: int, agent_type: str = "zi") -> None:
            self.unique_id = uid
            self.active = True
            self._type = agent_type

    class _MockLOB:
        def __init__(self) -> None:
            self._cancelled: list[int] = []
            self._sell_fills: list[dict] = []

        def cancel_orders(self, agent_id: int, tick: int) -> None:
            self._cancelled.append(agent_id)

        def total_bid_volume(self) -> int:
            return 500

        def submit_market_order(
            self, agent_id: int, side: str, qty: int, tick: int,
        ) -> tuple[list[dict], int]:
            fills = [{"tick": tick, "aggressor_id": agent_id,
                      "passive_id": 0, "price": 99.5, "qty": qty, "side": side}]
            return fills, 0

    class _MockModel:
        def __init__(self, n_agents: int = 20) -> None:
            self.tick = 0
            self.stress_signal = 0.0
            self.lob = _MockLOB()

            class _MockSchedule:
                def __init__(self, agents: list) -> None:
                    self.agents = agents
            # All agents are "ZI" for testing
            self.schedule = _MockSchedule(
                [_MockAgent(i) for i in range(n_agents)]
            )


    # ------------------------------------------------------------------
    # Test 1: Factory pattern
    # ------------------------------------------------------------------
    try:
        scenarios_config = [
            {"name": "liquidity_gap", "trigger_tick": 10,
             "zi_withdrawal_fraction": 0.50},
            {"name": "fat_finger", "trigger_tick": 10, "shock_size_pct": -5.0},
            {"name": "news_shock", "trigger_tick": 10, "sentiment_signal": -0.90},
        ]
        lg = StressInjector.from_config("liquidity_gap", scenarios_config)
        ff = StressInjector.from_config("fat_finger", scenarios_config)
        ns = StressInjector.from_config("news_shock", scenarios_config)
        assert isinstance(lg, LiquidityGapScenario)
        assert isinstance(ff, FatFingerScenario)
        assert isinstance(ns, NewsShockScenario)
        assert lg.trigger_tick == 10
        assert ff.trigger_tick == 10
        assert ns.trigger_tick == 10
        print("  [PASS] Test 1: factory pattern creates correct subclasses")
    except (AssertionError, Exception) as e:
        print(f"  [FAIL] Test 1: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 2: NewsShock fires and decays
    # ------------------------------------------------------------------
    try:
        model = _MockModel()
        ns = NewsShockScenario({"trigger_tick": 5, "sentiment_signal": -0.90})

        # Before trigger
        model.tick = 4
        ns.apply(model)
        assert model.stress_signal == 0.0, "Should not fire before trigger"

        # At trigger
        model.tick = 5
        ns.apply(model)
        assert model.stress_signal > 0.8, (
            f"Expected stress > 0.8 at trigger, got {model.stress_signal}"
        )
        peak = model.stress_signal

        # Decay for 10 ticks
        for t in range(6, 16):
            model.tick = t
            ns.apply(model)
        assert model.stress_signal < peak, "Stress should decay after trigger"
        assert model.stress_signal > 0, "Stress shouldn't reach 0 in 10 ticks"
        print(f"  [PASS] Test 2: NewsShock peak={peak:.3f}, "
              f"after 10 ticks={model.stress_signal:.3f}")
    except AssertionError as e:
        print(f"  [FAIL] Test 2: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 3: FatFinger fires
    # ------------------------------------------------------------------
    try:
        model = _MockModel()
        ff = FatFingerScenario({"trigger_tick": 5, "shock_size_pct": -5.0})
        model.tick = 5
        ff.apply(model)
        # Fires at 0.70, then decays by 0.005 in the same call = 0.695
        assert 0.69 <= model.stress_signal <= 0.70, (
            f"Expected ~0.695, got {model.stress_signal}"
        )
        initial_stress = model.stress_signal
        # Verify it only fires once -- second call just decays further
        model.tick = 5
        ff.apply(model)
        assert model.stress_signal < initial_stress, "Should decay on re-call"
        print(f"  [PASS] Test 3: FatFinger stress={initial_stress:.3f}, fires once")
    except AssertionError as e:
        print(f"  [FAIL] Test 3: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 4: Bad scenario name raises
    # ------------------------------------------------------------------
    try:
        StressInjector.from_config("nonexistent", [])
        print("  [FAIL] Test 4: should have raised ValueError")
        errors += 1
    except ValueError:
        print("  [PASS] Test 4: unknown scenario raises ValueError")
    except Exception as e:
        print(f"  [FAIL] Test 4: unexpected exception: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 5: NewsShock decay reaches zero eventually
    # ------------------------------------------------------------------
    try:
        model = _MockModel()
        ns = NewsShockScenario({"trigger_tick": 1, "sentiment_signal": -0.90})
        model.tick = 1
        ns.apply(model)
        for t in range(2, 1000):
            model.tick = t
            ns.apply(model)
        assert model.stress_signal == 0.0, (
            f"Expected 0.0 after 1000 ticks, got {model.stress_signal}"
        )
        print(f"  [PASS] Test 5: NewsShock decays to 0.0 after enough ticks")
    except AssertionError as e:
        print(f"  [FAIL] Test 5: {e}")
        errors += 1

    if errors == 0:
        print("\n=== ALL TESTS PASSED ===")
        sys.exit(0)
    else:
        print(f"\n=== {errors} TEST(S) FAILED ===")
        sys.exit(1)
