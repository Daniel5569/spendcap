"""spendcap: a hard USD budget cap for LLM agent loops."""
from .budget import Budget, BudgetExceeded, guarded
from .helpers import record_anthropic, record_openai

__all__ = ["Budget", "BudgetExceeded", "guarded", "record_openai", "record_anthropic"]
__version__ = "0.1.0"
