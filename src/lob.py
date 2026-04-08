"""
lob -- Continuous double-auction Limit Order Book engine with price-time priority.
Part of: Multi-Agent GenAI Flash Crash Study (Financial Innovation, 2025)
Hardware: i9-11950H . RTX A2000 4 GB . 32 GB RAM
Run with: py src/lob.py
"""
from __future__ import annotations

import os
# Set thread limits BEFORE numpy import to prevent oversubscription in workers
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import logging
from collections import deque
from typing import Optional

import numpy as np
from sortedcontainers import SortedDict

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GPU / NumPy fallback
# ---------------------------------------------------------------------------
def _get_array_module():
    """Return cupy if available with sufficient VRAM, else numpy."""
    try:
        import cupy as cp
        free_bytes, _total = cp.cuda.Device(0).mem_info
        if free_bytes > 500 * 1024 * 1024:
            logger.debug("CuPy available: using GPU for matrix ops.")
            return cp
        logger.debug("GPU VRAM low (%d MB free). Using NumPy.",
                      free_bytes // (1024 * 1024))
        return np
    except (ImportError, Exception) as exc:
        logger.debug("CuPy unavailable (%s). Using NumPy.", exc)
        return np


xp = _get_array_module()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def round_to_tick(price: float, tick_size: float) -> float:
    """Round *price* to the nearest *tick_size* increment."""
    return round(round(price / tick_size) * tick_size, 10)


# ---------------------------------------------------------------------------
# LimitOrderBook
# ---------------------------------------------------------------------------
class LimitOrderBook:
    """
    Continuous double-auction limit order book with price-time priority.

    Attributes:
        tick_size: Minimum price increment.
        lot_size:  Contract multiplier (informational; not enforced).
        lob_depth: Number of price levels tracked each side for snapshots.
        trade_log: All executed fills in chronological order.

    Performance:
        Designed for 500 agents x 1000 ticks on i9-11950H.
        Target: < 2 ms per tick for the full matching cycle.
    """

    def __init__(self, tick_size: float, lot_size: int, lob_depth: int) -> None:
        self.tick_size: float = tick_size
        self.lot_size: int = lot_size
        self.lob_depth: int = lob_depth

        # Bids: highest price first -> use negated keys
        self.bids: SortedDict = SortedDict()   # key = -price, val = deque[(agent_id, qty, ts)]
        # Asks: lowest price first -> use positive keys
        self.asks: SortedDict = SortedDict()   # key = +price, val = deque[(agent_id, qty, ts)]

        self.trade_log: list[dict] = []
        self.cancel_log: list[dict] = []

        self.mid_price_history: list[float] = []
        self.spread_history: list[float] = []
        self.depth_imbalance_history: list[float] = []

        self._last_mid: float = 0.0
        self._initial_price: float = 0.0

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def initialize(self, initial_price: float) -> None:
        """Seed the book with a reference price (used for fallback mid)."""
        self._initial_price = initial_price
        self._last_mid = initial_price
        logger.debug("LOB initialised at %.4f", initial_price)

    # ------------------------------------------------------------------
    # Best-price accessors
    # ------------------------------------------------------------------
    def best_bid(self) -> Optional[float]:
        """Return highest bid price, or None if bid side empty."""
        if not self.bids:
            return None
        return -self.bids.keys()[0]

    def best_ask(self) -> Optional[float]:
        """Return lowest ask price, or None if ask side empty."""
        if not self.asks:
            return None
        return self.asks.keys()[0]

    # ------------------------------------------------------------------
    # Mid-price and spread
    # ------------------------------------------------------------------
    def mid_price(self) -> float:
        """
        Return (best_bid + best_ask) / 2.

        Falls back to the last recorded mid-price if one side of the
        book is empty.  Updates ``_last_mid`` in place.
        """
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is not None and ba is not None:
            mid = (bb + ba) / 2.0
        elif bb is not None:
            mid = bb
        elif ba is not None:
            mid = ba
        else:
            mid = self._last_mid
        self._last_mid = mid
        return mid

    def spread(self) -> float:
        """
        Return best_ask - best_bid.

        Returns 0.0 if either side is empty.
        """
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is not None and ba is not None:
            return ba - bb
        return 0.0

    # ------------------------------------------------------------------
    # Depth imbalance
    # ------------------------------------------------------------------
    def depth_imbalance(self, n_levels: int = 5) -> float:
        """
        Compute order-book depth imbalance over the top *n_levels*.

        Returns (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-9),
        in the range [-1, +1].  Positive = more bids (buying pressure).
        """
        bid_vol = self._side_volume(self.bids, n_levels)
        ask_vol = self._side_volume(self.asks, n_levels)
        return (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-9)

    def _side_volume(self, side: SortedDict, n_levels: int) -> int:
        """Sum qty across the top *n_levels* of a book side."""
        total = 0
        for i, key in enumerate(side):
            if i >= n_levels:
                break
            for _aid, qty, _ts in side[key]:
                total += qty
        return total

    # ------------------------------------------------------------------
    # Self-crossing prevention
    # ------------------------------------------------------------------
    def _cancel_opposite(self, agent_id: int, side: str, tick: int) -> None:
        """
        Cancel the agent's resting orders on the *opposite* side.

        Before an agent submits a new limit order, cancel all resting
        orders the agent has on the opposite side of the book.
        An agent must never trade with itself.
        """
        opposite = self.asks if side == "bid" else self.bids
        to_remove: list[float] = []
        for key in list(opposite.keys()):
            q = opposite[key]
            before = len(q)
            opposite[key] = deque(
                (aid, qty, ts) for aid, qty, ts in q if aid != agent_id
            )
            removed = before - len(opposite[key])
            if removed:
                self.cancel_log.append(
                    {"tick": tick, "agent_id": agent_id,
                     "price": abs(key), "qty_orders": removed}
                )
            if not opposite[key]:
                to_remove.append(key)
        for key in to_remove:
            del opposite[key]

    # ------------------------------------------------------------------
    # Submit limit order
    # ------------------------------------------------------------------
    def submit_limit_order(
        self,
        agent_id: int,
        side: str,       # "bid" or "ask"
        price: float,
        qty: int,
        tick: int,
    ) -> list[dict]:
        """
        Add a limit order to the book.

        Before posting, cancel any resting orders the agent has on the
        opposite side (self-crossing prevention).  Then attempt to match.

        Returns:
            List of fill dicts produced by matching, possibly empty.
        """
        price = round_to_tick(price, self.tick_size)
        if qty <= 0:
            return []

        # Self-crossing prevention
        self._cancel_opposite(agent_id, side, tick)

        if side == "bid":
            key = -price
            book = self.bids
        else:
            key = price
            book = self.asks

        if key not in book:
            book[key] = deque()
        book[key].append((agent_id, qty, tick))

        return self.match(tick)

    # ------------------------------------------------------------------
    # Submit market order
    # ------------------------------------------------------------------
    def submit_market_order(
        self,
        agent_id: int,
        side: str,       # "buy" or "sell"
        qty: int,
        tick: int,
    ) -> tuple[list[dict], int]:
        """
        Walk through opposing side levels until *qty* is filled.

        Args:
            side: ``"buy"`` (aggressor lifts asks) or ``"sell"`` (aggressor hits bids).

        Returns:
            (fills, unfilled_qty).  Each fill is recorded in trade_log.
        """
        if qty <= 0:
            return [], 0

        # Self-crossing prevention
        self._cancel_opposite(
            agent_id, "bid" if side == "buy" else "ask", tick
        )

        fills: list[dict] = []
        remaining = qty
        contra = self.asks if side == "buy" else self.bids

        while remaining > 0 and contra:
            best_key = contra.keys()[0]
            level_price = best_key if side == "buy" else abs(best_key)
            queue = contra[best_key]

            while remaining > 0 and queue:
                passive_id, passive_qty, passive_ts = queue[0]
                fill_qty = min(remaining, passive_qty)
                fill = {
                    "tick": tick,
                    "aggressor_id": agent_id,
                    "passive_id": passive_id,
                    "price": float(level_price),
                    "qty": fill_qty,
                    "side": side,
                }
                fills.append(fill)
                self.trade_log.append(fill)
                remaining -= fill_qty
                if fill_qty == passive_qty:
                    queue.popleft()
                else:
                    queue[0] = (passive_id, passive_qty - fill_qty, passive_ts)

            if not queue:
                del contra[best_key]

        return fills, remaining

    # ------------------------------------------------------------------
    # Matching engine
    # ------------------------------------------------------------------
    def match(self, tick: int) -> list[dict]:
        """
        Match outstanding orders while best_bid >= best_ask.

        Fills at the **passive (maker) price**.
        Remove exhausted levels. Record fills in trade_log.

        Returns:
            List of fill dicts produced during this matching cycle.
        """
        fills: list[dict] = []
        while self.bids and self.asks:
            best_bid_key = self.bids.keys()[0]   # most-negative = highest price
            best_ask_key = self.asks.keys()[0]    # lowest price
            bid_price = -best_bid_key
            ask_price = best_ask_key

            if bid_price < ask_price:
                break

            bid_queue = self.bids[best_bid_key]
            ask_queue = self.asks[best_ask_key]

            bid_aid, bid_qty, bid_ts = bid_queue[0]
            ask_aid, ask_qty, ask_ts = ask_queue[0]

            fill_qty = min(bid_qty, ask_qty)
            # Aggressor = later timestamp; fill at passive (earlier) price
            if bid_ts >= ask_ts:
                fill_price = ask_price  # aggressor buy, passive ask (maker)
                aggressor_id = bid_aid
                passive_id = ask_aid
                fill_side = "buy"
            else:
                fill_price = bid_price  # aggressor sell, passive bid (maker)
                aggressor_id = ask_aid
                passive_id = bid_aid
                fill_side = "sell"

            fill = {
                "tick": tick,
                "aggressor_id": aggressor_id,
                "passive_id": passive_id,
                "price": float(fill_price),
                "qty": fill_qty,
                "side": fill_side,
            }
            fills.append(fill)
            self.trade_log.append(fill)

            # Update bid side
            if fill_qty == bid_qty:
                bid_queue.popleft()
                if not bid_queue:
                    del self.bids[best_bid_key]
            else:
                bid_queue[0] = (bid_aid, bid_qty - fill_qty, bid_ts)

            # Update ask side
            if fill_qty == ask_qty:
                ask_queue.popleft()
                if not ask_queue:
                    del self.asks[best_ask_key]
            else:
                ask_queue[0] = (ask_aid, ask_qty - fill_qty, ask_ts)

        return fills

    # ------------------------------------------------------------------
    # Cancel all orders for an agent
    # ------------------------------------------------------------------
    def cancel_orders(self, agent_id: int, tick: int) -> None:
        """Remove all resting orders belonging to *agent_id* from both sides."""
        for side_name, side in [("bid", self.bids), ("ask", self.asks)]:
            to_remove: list = []
            for key in list(side.keys()):
                q = side[key]
                before = len(q)
                side[key] = deque(
                    (aid, qty, ts) for aid, qty, ts in q if aid != agent_id
                )
                removed = before - len(side[key])
                if removed:
                    self.cancel_log.append(
                        {"tick": tick, "agent_id": agent_id,
                         "price": abs(key), "qty_orders": removed}
                    )
                if not side[key]:
                    to_remove.append(key)
            for key in to_remove:
                del side[key]

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------
    def snapshot(self, tick: int) -> dict:
        """
        Append mid_price(), spread, depth_imbalance() to their history lists.

        Returns:
            Dict with ``mid_price``, ``spread``, ``depth_imbalance``.
        """
        mid = self.mid_price()
        spr = self.spread()
        di = self.depth_imbalance(self.lob_depth)

        self.mid_price_history.append(mid)
        self.spread_history.append(spr)
        self.depth_imbalance_history.append(di)

        return {"mid_price": mid, "spread": spr, "depth_imbalance": di}

    # ------------------------------------------------------------------
    # Price-impact estimate (pre-trade analytics)
    # ------------------------------------------------------------------
    def price_impact_estimate(self, side: str, qty: int) -> float:
        """
        Walk the opposing side WITHOUT executing.

        Returns:
            Estimated average fill price minus current mid-price.
            Positive for buys (you pay more), negative for sells.
            Used by agents for pre-trade analytics.
        """
        mid = self.mid_price()
        contra = self.asks if side == "buy" else self.bids
        remaining = qty
        total_cost = 0.0

        for key in contra:
            level_price = key if side == "buy" else abs(key)
            for _aid, pq, _ts in contra[key]:
                fill = min(remaining, pq)
                total_cost += fill * level_price
                remaining -= fill
                if remaining <= 0:
                    break
            if remaining <= 0:
                break

        if qty == remaining:
            return 0.0
        filled = qty - remaining
        avg_price = total_cost / (filled + 1e-9)
        return avg_price - mid

    # ------------------------------------------------------------------
    # Depth matrix (for absorption ratio / PCA)
    # ------------------------------------------------------------------
    def depth_snapshot_matrix(self, n_levels: int = 10) -> np.ndarray:
        """
        Return a 1-D array of shape ``(2 * n_levels,)`` with bid volumes
        (best->worst) followed by ask volumes (best->worst).

        Used to build the ``(n_ticks, 2*n_levels)`` matrix for PCA
        in the absorption ratio computation. Optionally batched on GPU
        via CuPy if available.
        """
        row = xp.zeros(2 * n_levels, dtype=np.float64)
        for i, key in enumerate(self.bids):
            if i >= n_levels:
                break
            row[i] = sum(qty for _, qty, _ in self.bids[key])
        for i, key in enumerate(self.asks):
            if i >= n_levels:
                break
            row[n_levels + i] = sum(qty for _, qty, _ in self.asks[key])
        # Ensure numpy for downstream compatibility
        if hasattr(row, 'get'):
            return row.get()
        return np.asarray(row)

    # ------------------------------------------------------------------
    # Total bid/ask volume helpers
    # ------------------------------------------------------------------
    def total_bid_volume(self) -> int:
        """Sum of qty across all bid levels."""
        total = 0
        for key in self.bids:
            for _, qty, _ in self.bids[key]:
                total += qty
        return total

    def total_ask_volume(self) -> int:
        """Sum of qty across all ask levels."""
        total = 0
        for key in self.asks:
            for _, qty, _ in self.asks[key]:
                total += qty
        return total


# ===================================================================
# Self-contained test (Cell 1 prescribed tests)
# ===================================================================
if __name__ == "__main__":
    import sys

    print("=== Testing lob.py ===")
    errors = 0

    # ------------------------------------------------------------------
    # Test 1: Creates an LOB with tick_size=0.01
    #         Submits 5 limit bids and 5 limit asks that result in 3 fills
    # ------------------------------------------------------------------
    try:
        lob = LimitOrderBook(tick_size=0.01, lot_size=100, lob_depth=10)
        lob.initialize(initial_price=100.0)

        # 5 bids at decreasing prices
        lob.submit_limit_order(1, "bid", 100.02, 2, tick=1)
        lob.submit_limit_order(2, "bid", 100.01, 3, tick=1)
        lob.submit_limit_order(3, "bid", 100.00, 1, tick=1)
        lob.submit_limit_order(4, "bid",  99.99, 4, tick=1)
        lob.submit_limit_order(5, "bid",  99.98, 2, tick=1)

        # 5 asks — first 3 should cross the top bids and produce fills
        fills_total: list[dict] = []
        fills_total += lob.submit_limit_order(6,  "ask", 100.02, 1, tick=2)
        fills_total += lob.submit_limit_order(7,  "ask", 100.01, 2, tick=2)
        fills_total += lob.submit_limit_order(8,  "ask", 100.00, 1, tick=2)
        fills_total += lob.submit_limit_order(9,  "ask", 100.05, 3, tick=2)
        fills_total += lob.submit_limit_order(10, "ask", 100.06, 2, tick=2)

        # Should have at least 3 fills from crossing orders
        n_fills = len(fills_total)
        assert n_fills >= 3, f"Expected >= 3 fills, got {n_fills}"
        print(f"  [PASS] Test 1: limit orders produced {n_fills} fill(s)")
    except AssertionError as e:
        print(f"  [FAIL] Test 1: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 2: Submits 1 market order that walks 2 levels
    # ------------------------------------------------------------------
    try:
        lob2 = LimitOrderBook(tick_size=0.01, lot_size=100, lob_depth=10)
        lob2.initialize(initial_price=100.0)
        # Set up 3 bid levels
        lob2.submit_limit_order(1, "bid", 100.00, 2, tick=1)
        lob2.submit_limit_order(2, "bid",  99.99, 3, tick=1)
        lob2.submit_limit_order(3, "bid",  99.98, 5, tick=1)

        # Market sell walks 2 levels (qty=4 > level-0 qty=2)
        mkt_fills, unfilled = lob2.submit_market_order(10, "sell", 4, tick=2)
        assert len(mkt_fills) >= 2, (
            f"Expected >= 2 partial fills (walking 2 levels), got {len(mkt_fills)}"
        )
        assert unfilled == 0, f"Expected 0 unfilled, got {unfilled}"
        print(f"  [PASS] Test 2: market order walked {len(mkt_fills)} level(s), "
              f"unfilled={unfilled}")
    except AssertionError as e:
        print(f"  [FAIL] Test 2: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 3: Print the trade_log and current mid_price (from test 1)
    # ------------------------------------------------------------------
    print(f"\n  --- Trade log (test 1): {len(fills_total)} fills ---")
    for t in fills_total[:6]:
        print(f"    agg={t['aggressor_id']} pas={t['passive_id']} "
              f"p={t['price']:.2f} q={t['qty']} side={t.get('side','?')}")

    print(f"\n  --- Trade log (test 2): {len(mkt_fills)} fills ---")
    for t in mkt_fills:
        print(f"    agg={t['aggressor_id']} pas={t['passive_id']} "
              f"p={t['price']:.2f} q={t['qty']} side={t.get('side','?')}")

    # ------------------------------------------------------------------
    # Test 4: Assert mid_price is within [99.5, 100.5]
    # ------------------------------------------------------------------
    try:
        mid = lob.mid_price()
        assert 99.5 <= mid <= 100.5, f"mid_price {mid} outside [99.5, 100.5]"
        print(f"\n  [PASS] Test 4: mid_price = {mid:.4f} (within [99.5, 100.5])")
    except AssertionError as e:
        print(f"  [FAIL] Test 4: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 5 (edge case): Empty book fallback
    # ------------------------------------------------------------------
    try:
        lob3 = LimitOrderBook(tick_size=0.01, lot_size=100, lob_depth=10)
        lob3.initialize(initial_price=50.0)
        mid = lob3.mid_price()
        assert mid == 50.0, f"Expected 50.0, got {mid}"
        print(f"  [PASS] Test 5: empty book mid = {mid}")
    except AssertionError as e:
        print(f"  [FAIL] Test 5: {e}")
        errors += 1

    # ------------------------------------------------------------------
    # Test 6 (edge case): Depth imbalance sign
    # ------------------------------------------------------------------
    try:
        lob4 = LimitOrderBook(tick_size=0.01, lot_size=100, lob_depth=10)
        lob4.initialize(initial_price=100.0)
        lob4.submit_limit_order(1, "bid", 100.0, 10, tick=1)
        lob4.submit_limit_order(2, "ask", 100.01, 1, tick=1)
        di = lob4.depth_imbalance()
        assert di > 0, f"Expected positive imbalance (more bids), got {di}"
        print(f"  [PASS] Test 6: depth_imbalance = {di:.4f} (positive)")
    except AssertionError as e:
        print(f"  [FAIL] Test 6: {e}")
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
