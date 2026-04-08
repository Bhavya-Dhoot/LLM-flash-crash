"""
agents -- Agent definitions for the flash crash ABM (ZI, HP, LLM).
Part of: Multi-Agent GenAI Flash Crash Study (Financial Innovation, 2025)
Hardware: i9-11950H . RTX A2000 4 GB . 32 GB RAM
Run with: py src/agents.py
"""
from __future__ import annotations

import os
# Set thread limits BEFORE numpy import to prevent oversubscription in workers
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import json
import logging
import random
import time
from typing import Any, Optional

import mesa
import numpy as np
import openai

logger = logging.getLogger(__name__)


# ===================================================================
# Constants
# ===================================================================
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL_PRIMARY = "google/gemma-3-27b-it"
OPENAI_MODEL_ALT = "gpt-4o-mini"

VALID_ACTIONS = frozenset({
    "buy_limit", "sell_limit", "buy_market", "sell_market", "cancel_all", "hold"
})

# Cost estimates (USD per token)
COST_INPUT = {
    "google/gemma-3-27b-it":        0.00000020,
    "google/gemma-3-12b-it":        0.00000010,
    "meta/llama-3.1-70b-instruct":  0.00000035,
    "gpt-4o-mini":                  0.00000015,
}
COST_OUTPUT = {
    "google/gemma-3-27b-it":        0.00000020,
    "google/gemma-3-12b-it":        0.00000010,
    "meta/llama-3.1-70b-instruct":  0.00000035,
    "gpt-4o-mini":                  0.00000060,
}

GLOBAL_COST_CEILING_USD: float = 60.0
_global_cost: float = 0.0
_ceiling_warned: bool = False


def get_global_cost() -> float:
    """Return the accumulated global API cost in USD."""
    return _global_cost


def reset_global_cost() -> None:
    """Reset the global cost counter and warning flag to zero."""
    global _global_cost, _ceiling_warned
    _global_cost = 0.0
    _ceiling_warned = False


# ===================================================================
# Client Initialisation
# ===================================================================
def build_api_clients() -> dict[str, openai.OpenAI]:
    """
    Initialize both API clients from environment variables.
    Both use the openai SDK -- NVIDIA NIM just needs a custom base_url.

    Returns:
        {"nvidia": openai.OpenAI, "openai": openai.OpenAI}

    Raises:
        EnvironmentError if NVIDIA_API_KEY is not set.
    """
    nvidia_key = os.environ.get("NVIDIA_API_KEY", "")
    if not nvidia_key or not nvidia_key.startswith("nvapi-"):
        raise EnvironmentError(
            "NVIDIA_API_KEY not set or wrong format. "
            "Expected: nvapi-... "
            "Run: set NVIDIA_API_KEY=nvapi-..."
        )

    openai_key = os.environ.get("OPENAI_API_KEY", "")

    nvidia_client = openai.OpenAI(
        base_url=NVIDIA_BASE_URL,
        api_key=nvidia_key,
    )

    if openai_key and openai_key.startswith("sk-"):
        openai_client = openai.OpenAI(api_key=openai_key)
        logger.info("Both NVIDIA NIM and OpenAI clients initialised.")
    else:
        openai_client = openai.OpenAI(
            base_url=NVIDIA_BASE_URL,
            api_key=nvidia_key,
        )
        logger.warning(
            "OPENAI_API_KEY not set. Alt agents will also use NVIDIA NIM."
        )

    return {"nvidia": nvidia_client, "openai": openai_client}


# ===================================================================
# Safe API Call Wrapper
# ===================================================================
def safe_llm_call(
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 150,
    timeout_seconds: float = 3.0,
    max_retries: int = 3,
    agent_id: int = -1,
    tick: int = -1,
    temperature: float = 0.7,
) -> tuple[Optional[dict], float]:
    """
    Make one LLM API call (NVIDIA NIM or OpenAI) with full safety wrapping.

    Works identically for both providers -- the client object carries
    the base_url and api_key, so this function needs no provider-specific logic.

    Returns:
        (parsed_json_dict, cost_usd) on success.
        (None, 0.0) on any failure -- caller MUST use fallback_action().
    """
    global _global_cost, _ceiling_warned

    if _global_cost >= GLOBAL_COST_CEILING_USD:
        if not _ceiling_warned:
            _ceiling_warned = True
            logger.warning(
                "Global cost ceiling $%.2f reached. All subsequent "
                "LLM calls in this process will return None.",
                GLOBAL_COST_CEILING_USD,
            )
        return None, 0.0

    for attempt in range(max_retries):
        try:
            t0 = time.perf_counter()

            response = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                timeout=timeout_seconds,
            )

            latency_ms = (time.perf_counter() - t0) * 1000
            raw_text      = response.choices[0].message.content or ""
            input_tokens  = response.usage.prompt_tokens     if response.usage else 350
            output_tokens = response.usage.completion_tokens if response.usage else 80

            cost = (
                input_tokens  * COST_INPUT.get(model,  0.00000020) +
                output_tokens * COST_OUTPUT.get(model, 0.00000020)
            )
            _global_cost += cost

            parsed = json.loads(raw_text.strip())

            logger.debug(
                "Agent %d | tick %d | %.0f ms | %d+%d tok | $%.6f | %s",
                agent_id, tick, latency_ms,
                input_tokens, output_tokens, cost, model,
            )
            return parsed, cost

        except openai.RateLimitError:
            wait = 1.5 * (2 ** attempt)
            logger.warning(
                "Rate limit (agent=%d, tick=%d, attempt=%d). Waiting %.1f s.",
                agent_id, tick, attempt + 1, wait,
            )
            time.sleep(wait)

        except openai.APITimeoutError:
            logger.warning("Timeout (agent=%d, tick=%d). Using fallback.", agent_id, tick)
            return None, 0.0

        except openai.APIConnectionError as e:
            logger.warning("Connection error (agent=%d): %s. Using fallback.", agent_id, e)
            return None, 0.0

        except json.JSONDecodeError as e:
            logger.warning(
                "JSON parse error (agent=%d, tick=%d): %s.",
                agent_id, tick, e,
            )
            return None, 0.0

        except Exception as e:
            logger.error("Unexpected error (agent=%d, tick=%d): %s", agent_id, tick, e)
            return None, 0.0

    logger.error("All %d retries exhausted (agent=%d, tick=%d).", max_retries, agent_id, tick)
    return None, 0.0


# ===================================================================
# Response Validation
# ===================================================================
def validate_llm_response(
    parsed: dict,
    mid_price: float,
    tick_size: float,
    initial_price: float = 100.0,
) -> dict:
    """
    Validate and sanitise the LLM's JSON response.

    Raises ValueError if the response is unsalvageable.
    Never raises for price/qty issues -- sanitises instead.
    """
    if not isinstance(parsed, dict):
        raise ValueError(f"Response is not a dict: {type(parsed)}")

    action = parsed.get("action")
    if action not in VALID_ACTIONS:
        raise ValueError(f"Invalid action: {action!r}")

    price = parsed.get("price")
    qty   = parsed.get("qty", 0)

    if action in {"buy_limit", "sell_limit"}:
        if price is None:
            raise ValueError("Limit order requires a non-null price.")
        price = round(round(float(price) / tick_size) * tick_size, 10)
        price = max(initial_price * 0.5, min(initial_price * 3.0, price))

    try:
        qty = max(0, min(10, int(qty)))
    except (TypeError, ValueError):
        qty = 1

    return {
        "action":    action,
        "price":     price,
        "qty":       qty,
        "reasoning": str(parsed.get("reasoning", ""))[:200],
    }


# ===================================================================
# Fallback Action
# ===================================================================
def fallback_action(agent_id: int, tick: int, inventory: int) -> dict:
    """
    Always returns a valid action dict when the API call fails.
    Never raises. Never crashes the simulation.
    Reduces exposure if inventory is dangerously large.
    """
    logger.debug("Fallback: agent=%d, tick=%d, inventory=%d", agent_id, tick, inventory)
    if inventory > 30:
        return {"action": "sell_market", "price": None, "qty": 1,
                "reasoning": "fallback_reduce_long"}
    elif inventory < -30:
        return {"action": "buy_market",  "price": None, "qty": 1,
                "reasoning": "fallback_reduce_short"}
    else:
        return {"action": "hold", "price": None, "qty": 0,
                "reasoning": "fallback_hold"}


# ===================================================================
# Pre-Run Cost Estimation
# ===================================================================
def estimate_sweep_cost(
    n_llm_agents: int = 150,
    n_ticks: int = 1000,
    n_mc_runs: int = 20,
    nvidia_fraction: float = 0.8,
    avg_input_tokens: int = 350,
    avg_output_tokens: int = 80,
) -> None:
    """
    Print cost estimate and ask for confirmation before a real sweep.
    Call this at the start of run_sweep.py BEFORE any API calls.
    """
    total_calls   = n_llm_agents * n_ticks * n_mc_runs
    nvidia_calls  = int(total_calls * nvidia_fraction)
    openai_calls  = total_calls - nvidia_calls

    def call_cost(n: int, model: str) -> float:
        return n * (
            avg_input_tokens  * COST_INPUT.get(model,  0.00000020) +
            avg_output_tokens * COST_OUTPUT.get(model, 0.00000020)
        )

    nvidia_cost = call_cost(nvidia_calls, NVIDIA_MODEL_PRIMARY)
    openai_cost = call_cost(openai_calls, OPENAI_MODEL_ALT)
    total_cost  = nvidia_cost + openai_cost

    print(f"\n{'='*50}")
    print(f"  Estimated sweep cost")
    print(f"{'='*50}")
    print(f"  Total API calls:  {total_calls:,}")
    print(f"  NVIDIA NIM calls: {nvidia_calls:,}  -> ${nvidia_cost:.2f}")
    print(f"  OpenAI calls:     {openai_calls:,}   -> ${openai_cost:.2f}")
    print(f"  TOTAL ESTIMATE:   ${total_cost:.2f}")
    print(f"  Cost ceiling:     ${GLOBAL_COST_CEILING_USD:.2f}")
    print(f"{'='*50}")

    if total_cost > GLOBAL_COST_CEILING_USD:
        print("  WARNING: Estimate exceeds ceiling. Reduce n_mc_runs or use mock run.")


# ===================================================================
# Mock Client (Zero API Cost -- Cell 9 Testing)
# ===================================================================
class MockLLMClient:
    """
    Drop-in replacement for openai.OpenAI during Cell 9 testing.
    Mimics the openai SDK interface exactly.  Zero real API cost.
    Both NVIDIA and OpenAI clients can be mocked with this class.
    """

    class _Usage:
        prompt_tokens = 350
        completion_tokens = 80

    class _Message:
        def __init__(self, content: str) -> None:
            self.content = content

    class _Choice:
        def __init__(self, content: str) -> None:
            self.message = MockLLMClient._Message(content)

    class _Response:
        def __init__(self, content: str) -> None:
            self.choices = [MockLLMClient._Choice(content)]
            self.usage   = MockLLMClient._Usage()

    class chat:
        class completions:
            @staticmethod
            def create(**kwargs: Any) -> "MockLLMClient._Response":
                action = random.choices(
                    ["buy_limit", "sell_limit", "hold", "cancel_all", "buy_market"],
                    weights=[0.25, 0.25, 0.30, 0.10, 0.10],
                )[0]
                price = round(100.0 + random.uniform(-0.5, 0.5), 2)
                payload = {
                    "action":    action,
                    "price":     price if "limit" in action else None,
                    "qty":       random.randint(1, 3) if action not in {"hold", "cancel_all"} else 0,
                    "reasoning": "mock response -- no API call made",
                }
                return MockLLMClient._Response(json.dumps(payload))


# ===================================================================
# Prompt Templates
# ===================================================================
PROMPT_TEMPLATES: dict[str, dict[str, str]] = {
    "momentum_aware_v1": {
        "system": (
            "You are an algorithmic trading agent operating in a continuous "
            "double auction market. You observe real-time market microstructure "
            "data and must decide your next action. "
            "Always respond in valid JSON only. No commentary."
        ),
        "user_template": (
            "MARKET STATE (tick {tick}):\n"
            "- Mid price: {mid_price:.4f}\n"
            "- Bid-ask spread: {spread:.4f}\n"
            "- Depth imbalance (top 5 levels): {depth_imbalance:.4f}  "
            "[range -1 to +1; positive = more bids]\n"
            "- Recent price returns (last 10 ticks): {returns}\n"
            "- Trade intensity (trades/last 10 ticks): {trade_intensity}\n"
            "- Your current inventory: {inventory} lots "
            "(positive=long, negative=short)\n"
            "- Your unrealized PnL: {upnl:.2f}\n"
            "- Market stress signal: {stress_signal:.4f}  "
            "[0=calm, 1=extreme stress]\n"
            "\n"
            "DECISION: Output JSON with exactly these fields:\n"
            '{{\n'
            '  "action": "buy_limit" | "sell_limit" | "buy_market" | '
            '"sell_market" | "cancel_all" | "hold",\n'
            '  "price": <float or null if market/hold/cancel>,\n'
            '  "qty": <integer 1-10 or 0 if hold/cancel>,\n'
            '  "reasoning": "<one sentence>"\n'
            '}}'
        ),
    },
    "contrarian_v1": {
        "system": (
            "You are a contrarian mean-reversion trading agent. "
            "You profit from overreactions. "
            "Respond in valid JSON only."
        ),
        "user_template": (
            "MARKET STATE (tick {tick}):\n"
            "- Mid price: {mid_price:.4f}\n"
            "- 20-tick VWAP: {vwap_20:.4f}\n"
            "- Price deviation from VWAP: {vwap_deviation:.4f}\n"
            "- RSI-14 approximation: {rsi:.2f}\n"
            "- Order book imbalance: {depth_imbalance:.4f}\n"
            "- Your inventory: {inventory} lots\n"
            "- Stress signal: {stress_signal:.4f}\n"
            "\n"
            "DECISION: Output JSON:\n"
            '{{\n'
            '  "action": "buy_limit" | "sell_limit" | "buy_market" | '
            '"sell_market" | "cancel_all" | "hold",\n'
            '  "price": <float or null>,\n'
            '  "qty": <integer 1-10 or 0>,\n'
            '  "reasoning": "<one sentence>"\n'
            '}}'
        ),
    },
}


# ===================================================================
# Helper: build market state dict for prompt formatting
# ===================================================================
def _build_market_state(
    model: Any,
    agent_inventory: int,
    agent_upnl: float,
    template_id: str,
) -> dict:
    """
    Build the market_state dict from the LOB snapshot for prompt formatting.

    Constructs all fields required by the given prompt template.
    """
    lob = model.lob
    mid = lob.mid_price()
    spr = lob.spread()
    di  = lob.depth_imbalance()
    tick = model.tick

    # Recent returns (last 10 ticks)
    hist = lob.mid_price_history
    if len(hist) >= 2:
        window = hist[-min(10, len(hist)):]
        returns = [round((window[i] - window[i - 1]) / (window[i - 1] + 1e-9), 6)
                   for i in range(1, len(window))]
    else:
        returns = [0.0]

    # Trade intensity (trades in last 10 ticks)
    recent_trades = [t for t in lob.trade_log if t["tick"] > tick - 10]
    trade_intensity = len(recent_trades)

    state = {
        "tick": tick,
        "mid_price": mid,
        "spread": spr,
        "depth_imbalance": di,
        "returns": returns,
        "trade_intensity": trade_intensity,
        "inventory": agent_inventory,
        "upnl": agent_upnl,
        "stress_signal": model.stress_signal,
    }

    # Additional fields for contrarian_v1
    if template_id == "contrarian_v1":
        # 20-tick VWAP
        if len(hist) >= 2:
            vwap_window = hist[-min(20, len(hist)):]
            vwap_20 = float(np.mean(vwap_window))
        else:
            vwap_20 = mid
        state["vwap_20"] = vwap_20
        state["vwap_deviation"] = mid - vwap_20

        # RSI-14 approximation
        if len(hist) >= 15:
            diffs = np.diff(hist[-15:])
            gains = np.sum(diffs[diffs > 0])
            losses = -np.sum(diffs[diffs < 0])
            if losses < 1e-9:
                rsi = 100.0
            else:
                rs = gains / (losses + 1e-9)
                rsi = 100.0 - 100.0 / (1.0 + rs)
        else:
            rsi = 50.0
        state["rsi"] = rsi

    return state


# ===================================================================
# AGENT 1: ZeroIntelligenceAgent (ZI)
# ===================================================================
class ZeroIntelligenceAgent(mesa.Agent):
    """
    Zero-intelligence random liquidity provider.

    Each tick: with prob 0.5 submit a limit order, else cancel all and
    resubmit.  Side: random 50/50.  Price: Uniform(mid +/- 3*tick_size).
    Qty: Uniform(1,5).  Can be withdrawn by stress injectors.

    Attributes:
        active: Whether the agent is currently submitting orders.
        last_action: The last action taken (for data collection).
        inventory: Running position (positive=long, negative=short).
    """

    def __init__(self, unique_id: int, model: mesa.Model) -> None:
        super().__init__(unique_id, model)
        self.active: bool = True
        self.last_action: str = "hold"
        self.inventory: int = 0

    def step(self) -> None:
        """Execute one tick of ZI behaviour."""
        if not self.active:
            self.last_action = "hold"
            return

        lob = self.model.lob
        tick = self.model.tick
        mid = lob.mid_price()
        tick_size = lob.tick_size

        # With prob 0.5: cancel all and resubmit; else just submit
        if self.model.random.random() < 0.5:
            lob.cancel_orders(self.unique_id, tick)

        # Price: uniform within +/- 3 ticks of mid
        spread_half = 3 * tick_size
        price = mid + self.model.random.uniform(-spread_half, spread_half)
        price = round(round(price / tick_size) * tick_size, 10)

        # Quantity: 1-5 lots
        qty = self.model.random.randint(1, 5)

        # Direction: 50/50
        if self.model.random.random() < 0.5:
            side = "bid"
            self.last_action = "buy_limit"
        else:
            side = "ask"
            self.last_action = "sell_limit"

        fills = lob.submit_limit_order(self.unique_id, side, price, qty, tick)

        # Update inventory from fills
        for fill in fills:
            if fill["aggressor_id"] == self.unique_id:
                self.inventory += fill["qty"] if side == "bid" else -fill["qty"]
            elif fill["passive_id"] == self.unique_id:
                self.inventory += fill["qty"] if side == "ask" else -fill["qty"]


# ===================================================================
# AGENT 2: HumanProxyAgent (HP)
# ===================================================================
class HumanProxyAgent(mesa.Agent):
    """
    Simplified inventory-based rational agent representing slow human traders.

    Maintains a private valuation drawn once from Normal(100, 2).
    Buys when mid < valuation - threshold, sells when mid > valuation + threshold.
    Introduces mean-reversion pressure.

    Attributes:
        valuation: Private fundamental value estimate.
        threshold: Deadband width (default 0.5).
        inventory: Running position.
        last_action: Last action taken.
    """

    def __init__(self, unique_id: int, model: mesa.Model) -> None:
        super().__init__(unique_id, model)
        initial_price = model.config["market"]["initial_price"]
        self.valuation: float = float(np.random.normal(initial_price, 2.0))
        self.threshold: float = 0.5
        self.last_action: str = "hold"
        self.inventory: int = 0

    def step(self) -> None:
        """Execute one tick of HP mean-reversion logic."""
        lob = self.model.lob
        tick = self.model.tick
        mid = lob.mid_price()
        spr = lob.spread()

        if mid < self.valuation - self.threshold:
            # Undervalued: buy at valuation - 0.5*spread
            price = round(self.valuation - 0.5 * spr, 4)
            fills = lob.submit_limit_order(self.unique_id, "bid", price, 2, tick)
            self.last_action = "buy_limit"
            for fill in fills:
                if fill["aggressor_id"] == self.unique_id or fill["passive_id"] == self.unique_id:
                    self.inventory += fill["qty"]

        elif mid > self.valuation + self.threshold:
            # Overvalued: sell at valuation + 0.5*spread
            price = round(self.valuation + 0.5 * spr, 4)
            fills = lob.submit_limit_order(self.unique_id, "ask", price, 2, tick)
            self.last_action = "sell_limit"
            for fill in fills:
                if fill["aggressor_id"] == self.unique_id or fill["passive_id"] == self.unique_id:
                    self.inventory -= fill["qty"]

        else:
            self.last_action = "hold"


# ===================================================================
# AGENT 3: LLMAgent
# ===================================================================
class LLMAgent(mesa.Agent):
    """
    LLM-powered trading agent -- the core experimental agent.

    Uses the NVIDIA NIM or OpenAI API via the openai SDK.
    Prompt templates stored as class-level dict.
    Includes cost tracking, inventory limits, and fallback safety.

    Attributes:
        model_name: LLM model identifier.
        prompt_template_id: Key into PROMPT_TEMPLATES.
        api_client: openai.OpenAI (or MockLLMClient) instance.
        homogeneity_group: "primary" or "alt".
        inventory: Running position.
        cost_usd: Accumulated API cost for this agent.
        action_history: List of encoded actions (-1=sell, 0=hold, +1=buy).
    """

    def __init__(
        self,
        unique_id: int,
        model: mesa.Model,
        model_name: str,
        prompt_template_id: str,
        api_client: Any,
        homogeneity_group: str = "primary",
    ) -> None:
        super().__init__(unique_id, model)
        self.model_name: str = model_name
        self.prompt_template_id: str = prompt_template_id
        self.api_client: Any = api_client
        self.homogeneity_group: str = homogeneity_group

        self.inventory: int = 0
        self.cost_usd: float = 0.0
        self.last_action: str = "hold"
        self.action_history: list[int] = []
        self.action_log: list[dict] = []

    def step(self) -> None:
        """
        Execute one tick of LLM-driven trading.

        Steps:
          1. Build market state dict from LOB snapshot.
          2. Format the prompt template.
          3. Call the API (with safe_llm_call wrapper).
          4. Parse and validate JSON response.
          5. Execute the action via the LOB.
          6. Record action details.
        """
        lob = self.model.lob
        tick = self.model.tick
        mid = lob.mid_price()
        tick_size = lob.tick_size

        # --- Inventory limit: force offsetting market order if |inv| > 50 ---
        if abs(self.inventory) > 50:
            if self.inventory > 0:
                lob.submit_market_order(self.unique_id, "sell", 1, tick)
                self.inventory -= 1
                self.last_action = "sell_market"
            else:
                lob.submit_market_order(self.unique_id, "buy", 1, tick)
                self.inventory += 1
                self.last_action = "buy_market"
            self.action_history.append(
                -1 if "sell" in self.last_action else 1
            )
            return

        # --- 1. Build market state ---
        upnl = self.inventory * (mid - self.model.config["market"]["initial_price"])
        state = _build_market_state(
            self.model, self.inventory, upnl, self.prompt_template_id,
        )

        # --- 2. Format prompt ---
        template = PROMPT_TEMPLATES[self.prompt_template_id]
        system_prompt = template["system"]
        user_prompt = template["user_template"].format(**state)

        # --- 3. Call the API ---
        t0 = time.perf_counter()
        parsed, cost = safe_llm_call(
            client=self.api_client,
            model=self.model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            agent_id=self.unique_id,
            tick=tick,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        self.cost_usd += cost

        # --- 4. Parse and validate ---
        if parsed is None:
            decision = fallback_action(self.unique_id, tick, self.inventory)
        else:
            try:
                decision = validate_llm_response(parsed, mid, tick_size)
            except ValueError as e:
                logger.warning(
                    "Validation failed (agent=%d, tick=%d): %s",
                    self.unique_id, tick, e,
                )
                decision = fallback_action(self.unique_id, tick, self.inventory)

        action = decision["action"]
        price  = decision["price"]
        qty    = decision["qty"]

        # --- 5. Execute ---
        if action == "buy_limit" and price is not None and qty > 0:
            fills = lob.submit_limit_order(self.unique_id, "bid", price, qty, tick)
            for f in fills:
                if f["aggressor_id"] == self.unique_id:
                    self.inventory += f["qty"]

        elif action == "sell_limit" and price is not None and qty > 0:
            fills = lob.submit_limit_order(self.unique_id, "ask", price, qty, tick)
            for f in fills:
                if f["aggressor_id"] == self.unique_id:
                    self.inventory -= f["qty"]

        elif action == "buy_market" and qty > 0:
            fills, _ = lob.submit_market_order(self.unique_id, "buy", qty, tick)
            for f in fills:
                self.inventory += f["qty"]

        elif action == "sell_market" and qty > 0:
            fills, _ = lob.submit_market_order(self.unique_id, "sell", qty, tick)
            for f in fills:
                self.inventory -= f["qty"]

        elif action == "cancel_all":
            lob.cancel_orders(self.unique_id, tick)

        # hold: do nothing

        self.last_action = action
        self.model._llm_action_count += 1

        # --- 6. Record ---
        action_code = 0
        if "buy" in action:
            action_code = 1
        elif "sell" in action:
            action_code = -1
        self.action_history.append(action_code)

        self.action_log.append({
            "tick": tick,
            "agent_id": self.unique_id,
            "action": action,
            "price": price,
            "qty": qty,
            "reasoning": decision.get("reasoning", ""),
            "latency_ms": round(latency_ms, 1),
            "api_cost_usd": cost,
        })


# ===================================================================
# Self-contained test (Cell 2 prescribed tests)
# ===================================================================
if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from lob import LimitOrderBook

    print("=== Testing agents.py ===")
    errors = 0

    # Create a minimal model for testing
    class _MockModel(mesa.Model):
        def __init__(self) -> None:
            super().__init__()
            self.config = {
                "market": {"initial_price": 100.0, "tick_size": 0.01,
                           "lot_size": 100, "lob_depth": 10},
                "simulation": {"n_agents": 10, "n_ticks": 5},
            }
            self.lob = LimitOrderBook(tick_size=0.01, lot_size=100, lob_depth=10)
            self.lob.initialize(initial_price=100.0)
            self.tick = 0
            self.stress_signal = 0.0
            self._llm_action_count = 0
            self.schedule = mesa.time.RandomActivation(self)

    mock_model = _MockModel()

    # Seed the book with some liquidity
    for i in range(5):
        mock_model.lob.submit_limit_order(900 + i, "bid", 99.95 + i * 0.01, 3, tick=0)
        mock_model.lob.submit_limit_order(910 + i, "ask", 100.05 + i * 0.01, 3, tick=0)

    # Test 1: ZI agent step
    try:
        zi = ZeroIntelligenceAgent(1, mock_model)
        mock_model.tick = 1
        zi.step()
        assert zi.last_action in ("buy_limit", "sell_limit"), f"Unexpected: {zi.last_action}"
        print(f"  [PASS] Test 1: ZI agent step -> {zi.last_action}")
    except AssertionError as e:
        print(f"  [FAIL] Test 1: {e}")
        errors += 1

    # Test 2: HP agent step
    try:
        hp = HumanProxyAgent(2, mock_model)
        mock_model.tick = 2
        hp.step()
        assert hp.last_action in ("buy_limit", "sell_limit", "hold"), f"Unexpected: {hp.last_action}"
        print(f"  [PASS] Test 2: HP agent step -> {hp.last_action}")
    except AssertionError as e:
        print(f"  [FAIL] Test 2: {e}")
        errors += 1

    # Test 3: LLM agent with MockLLMClient -- the Cell 2 prescribed test
    #   "Mock the API call ... to return a canned JSON response:
    #    {"action": "buy_limit", "price": 99.95, "qty": 2, "reasoning": "test"}
    #   Run one LLMAgent step. Assert the returned action is "buy_limit"."
    try:
        # Create a deterministic mock that always returns buy_limit @ 99.95
        class _DeterministicMock:
            """Returns a fixed canned response for the prescribed test."""
            class _U:
                prompt_tokens = 350
                completion_tokens = 80
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs: Any) -> Any:
                        canned = json.dumps({
                            "action": "buy_limit",
                            "price": 99.95,
                            "qty": 2,
                            "reasoning": "test",
                        })
                        class R:
                            class choices_item:
                                class message:
                                    content = canned
                            choices = [choices_item()]
                            usage = _DeterministicMock._U()
                        return R()

        det_client = _DeterministicMock()
        mock_model.lob.snapshot(0)
        llm = LLMAgent(
            unique_id=3,
            model=mock_model,
            model_name="google/gemma-3-27b-it",
            prompt_template_id="momentum_aware_v1",
            api_client=det_client,
            homogeneity_group="primary",
        )
        mock_model.tick = 3
        llm.step()
        assert llm.last_action == "buy_limit", f"Expected buy_limit, got {llm.last_action}"
        assert len(llm.action_history) == 1
        assert llm.action_history[0] == 1  # buy = +1
        print(f"  [PASS] Test 3: LLM agent (deterministic mock) -> {llm.last_action}")
    except AssertionError as e:
        print(f"  [FAIL] Test 3: {e}")
        errors += 1

    # Test 4: fallback_action
    try:
        fb = fallback_action(99, 1, 35)
        assert fb["action"] == "sell_market", f"Expected sell_market for inv=35, got {fb['action']}"
        fb2 = fallback_action(99, 1, 0)
        assert fb2["action"] == "hold", f"Expected hold for inv=0, got {fb2['action']}"
        print(f"  [PASS] Test 4: fallback_action for high/zero inventory")
    except AssertionError as e:
        print(f"  [FAIL] Test 4: {e}")
        errors += 1

    # Test 5: validate_llm_response
    try:
        good = validate_llm_response(
            {"action": "buy_limit", "price": 99.95, "qty": 2, "reasoning": "test"},
            mid_price=100.0, tick_size=0.01,
        )
        assert good["action"] == "buy_limit"
        assert good["price"] == 99.95
        print(f"  [PASS] Test 5: validate_llm_response")
    except (AssertionError, ValueError) as e:
        print(f"  [FAIL] Test 5: {e}")
        errors += 1

    # Test 6: MockLLMClient (random mock for sweep testing)
    try:
        mc = MockLLMClient()
        resp = mc.chat.completions.create(model="test", messages=[])
        raw = resp.choices[0].message.content
        parsed = json.loads(raw)
        assert parsed["action"] in VALID_ACTIONS, f"Invalid action from mock: {parsed['action']}"
        print(f"  [PASS] Test 6: MockLLMClient -> {parsed['action']}")
    except AssertionError as e:
        print(f"  [FAIL] Test 6: {e}")
        errors += 1

    if errors == 0:
        print("\n=== ALL TESTS PASSED ===")
        sys.exit(0)
    else:
        print(f"\n=== {errors} TEST(S) FAILED ===")
        sys.exit(1)
