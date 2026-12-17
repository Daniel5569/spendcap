# spendcap

A hard USD budget cap for LLM agent loops. Pure Python, no dependencies.

## The problem

Some long-running or "persistent" model modes have a deadline but no spending limit.
Retries, tool calls and growing context all add to the bill.
spendcap is the missing cap: you record usage, it stops your loop when the money is gone.

## Install

    pip install git+https://github.com/Daniel5569/spendcap.git

Python >= 3.9.

## Example

Prices are always passed by you. These are example prices from the announcement
($8 / $40 per million tokens), check your provider's pricing page.

```python
from spendcap import Budget, BudgetExceeded, guarded, record_openai

prices = {"big-model": {"input": 8, "output": 40}}  # example prices, check your provider
budget = Budget(5.00, prices, warn_at=(0.5, 0.8),
                on_warn=lambda frac, spent, limit: print(f"{frac:.0%} used: ${spent:.2f}/${limit:.2f}"))

def save_state(exc): print("stopping:", exc)

with guarded(budget, cleanup=save_state):
    while not done:
        budget.check_can_spend(0.50)          # raises BEFORE a call that could blow the cap
        response = client.responses.create(...)
        record_openai(budget, response)       # raises AFTER recording if the limit was crossed
print(budget.summary())
```

`record_anthropic(budget, response)` does the same for Anthropic responses.
Both accept SDK objects or plain dicts. For anything else call
`budget.record(model, input_tokens, output_tokens, cached_input_tokens=0)`.

## How warnings work

`warn_at` is a list of fractions of the limit. `on_warn(fraction, spent, limit)` is called
once per threshold, the first time spending reaches it. If one call crosses several
thresholds, each fires once.

## Behaviour

- `check_can_spend(usd)` raises `BudgetExceeded` before spending if spent + estimate > limit.
- `record(...)` raises `BudgetExceeded` after recording if the call pushed spending over the limit.
- Unknown model raises `ValueError`. It is never counted as free.
- Cached tokens use `cached_input` if you set it, otherwise the `input` price.
- Thread-safe. `summary()` returns spent, limit, remaining, per-model breakdown and calls.

## What this does not do

- It does not call any API.
- It does not know prices. You provide them and keep them current.
- It cannot stop a single request that is already running; it only counts what you report.
- It does not persist spending across processes.
- Providers often return a dated model name (for example `model-2026-12-01`). Prices are matched exactly, so pass `model=` or add that name to `prices`; an unmatched name raises instead of being counted as free.
- Anthropic cache writes (`cache_creation_input_tokens`) are not priced separately yet.

## License

MIT
