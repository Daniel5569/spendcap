from __future__ import annotations

import functools
import threading
from contextlib import contextmanager
from decimal import Decimal
from typing import Callable, Dict, Optional, Sequence

_MILLION = Decimal(1_000_000)


class BudgetExceeded(Exception):
    """Raised when the budget limit is (or would be) exceeded."""

    def __init__(self, spent: float, limit: float, model: Optional[str] = None, message: str = ""):
        self.spent = spent
        self.limit = limit
        self.model = model
        super().__init__(message or f"budget exceeded: spent ${spent:.6f} of ${limit:.6f} (model={model})")


def _d(x) -> Decimal:
    return Decimal(str(x))


class Budget:
    def __init__(self, limit_usd: float, prices: dict, warn_at: Sequence[float] = (0.5, 0.8),
                 on_warn: Optional[Callable[[float, float, float], None]] = None):
        if limit_usd <= 0:
            raise ValueError("limit_usd must be > 0")
        for model, p in prices.items():
            if "input" not in p or "output" not in p:
                raise ValueError(f"prices for {model!r} need 'input' and 'output'")
        self.limit = _d(limit_usd)
        self.prices = {m: {k: _d(v) for k, v in p.items()} for m, p in prices.items()}
        self.warn_at = sorted(set(float(t) for t in warn_at))
        self.on_warn = on_warn
        self._spent = Decimal(0)
        self._calls = 0
        self._by_model: Dict[str, dict] = {}
        self._fired = set()
        self._lock = threading.Lock()

    def cost(self, model: str, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> Decimal:
        """Cost in USD of a call, without recording it. Raises ValueError for unknown model."""
        if model not in self.prices:
            raise ValueError(f"unknown model {model!r}: no price configured")
        if min(input_tokens, output_tokens, cached_input_tokens) < 0:
            raise ValueError("token counts must be >= 0")
        p = self.prices[model]
        cached = min(cached_input_tokens, input_tokens)  # cached tokens are a subset of input_tokens
        fresh = input_tokens - cached
        cached_price = p.get("cached_input", p["input"])
        return (fresh * p["input"] + cached * cached_price + output_tokens * p["output"]) / _MILLION

    def record(self, model: str, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
        """Add a call's cost. Raises BudgetExceeded after recording if the limit was crossed."""
        c = self.cost(model, input_tokens, output_tokens, cached_input_tokens)
        warnings = []
        with self._lock:
            self._spent += c
            self._calls += 1
            m = self._by_model.setdefault(model, {"cost": Decimal(0), "calls": 0,
                                                  "input_tokens": 0, "output_tokens": 0,
                                                  "cached_input_tokens": 0})
            m["cost"] += c
            m["calls"] += 1
            m["input_tokens"] += input_tokens
            m["output_tokens"] += output_tokens
            m["cached_input_tokens"] += cached_input_tokens
            spent, limit = self._spent, self.limit
            frac = spent / limit
            for t in self.warn_at:
                if t not in self._fired and frac >= _d(t):
                    self._fired.add(t)
                    warnings.append(t)
        if self.on_warn:
            for t in warnings:
                self.on_warn(t, float(spent), float(limit))
        if spent > limit:
            raise BudgetExceeded(float(spent), float(limit), model)
        return float(c)

    def check_can_spend(self, estimated_usd: float, model: Optional[str] = None) -> None:
        """Raise BudgetExceeded before spending if spent + estimate would exceed the limit."""
        with self._lock:
            spent = self._spent
            if spent + _d(estimated_usd) > self.limit:
                raise BudgetExceeded(float(spent), float(self.limit), model,
                                     f"estimated ${estimated_usd} would exceed limit "
                                     f"(spent ${float(spent):.6f} of ${float(self.limit):.6f})")

    @property
    def spent(self) -> float:
        with self._lock:
            return float(self._spent)

    @property
    def remaining(self) -> float:
        with self._lock:
            return float(max(self.limit - self._spent, Decimal(0)))

    def summary(self) -> dict:
        with self._lock:
            q = Decimal("0.000001")
            return {
                "spent": float(self._spent.quantize(q)),
                "limit": float(self.limit),
                "remaining": float(max(self.limit - self._spent, Decimal(0)).quantize(q)),
                "calls": self._calls,
                "models": {k: {**v, "cost": float(v["cost"].quantize(q))} for k, v in self._by_model.items()},
            }


class guarded:
    """Context manager and decorator. On BudgetExceeded, run cleanup(exc) then re-raise."""

    def __init__(self, budget: Budget, cleanup: Optional[Callable[[BudgetExceeded], None]] = None):
        self.budget = budget
        self.cleanup = cleanup

    def __enter__(self):
        return self.budget

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and issubclass(exc_type, BudgetExceeded) and self.cleanup:
            self.cleanup(exc)
        return False  # always re-raise

    def __call__(self, fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            with self:
                return fn(*a, **kw)
        return wrapper
