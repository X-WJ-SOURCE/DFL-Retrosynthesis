"""Actual single-molecule prediction attempts, not node expansions."""
from time import monotonic


class SearchTimeLimitReached(RuntimeError):
    pass


class PredictionBudgetExhausted(RuntimeError):
    pass


class PredictionBudget:
    def __init__(self, limit):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        self.limit = limit
        self.used = 0
        self.deadline = None

    def check_time(self):
        if self.deadline is not None and monotonic() >= self.deadline:
            raise SearchTimeLimitReached("search wall-clock limit reached")

    @property
    def remaining(self):
        return self.limit - self.used

    def charge(self):
        self.check_time()
        if self.remaining == 0:
            raise PredictionBudgetExhausted("single-molecule prediction budget exhausted")
        self.used += 1
