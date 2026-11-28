"""Paired root-success feedback with a hard aggregate prediction-call ceiling."""
import math
import random


class FeedbackLimitReached(RuntimeError):
    pass


class PairedRootFeedback:
    def __init__(self, root_budget, total_call_limit, sigma, learning_rate,
                 run_root, perturbation_seed):
        for name, value in (("root_budget", root_budget),
                            ("total_call_limit", total_call_limit)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(name + " must be a positive integer")
        for name, value in (("sigma", sigma), ("learning_rate", learning_rate)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        if not callable(run_root):
            raise ValueError("run_root must be callable")
        self.root_budget = root_budget
        self.total_call_limit = total_call_limit
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.run_root = run_root
        self.random = random.Random(perturbation_seed)
        self.used = 0
        self.pairs = []
        self.faulted = False

    def pair(self, theta, target, seed):
        if self.faulted:
            raise FeedbackLimitReached("feedback halted after unaccounted root call")
        if not theta or any(not isinstance(x, (int, float)) or isinstance(x, bool)
                            or not math.isfinite(x) for x in theta):
            raise ValueError("theta must be a nonempty finite vector")
        # Reserve both complete root budgets before running either arm. No half-pair
        # can be started when the aggregate cap cannot accommodate both arms.
        if self.total_call_limit - self.used < 2 * self.root_budget:
            raise FeedbackLimitReached("insufficient aggregate allowance for a complete pair")
        epsilon = [self.random.gauss(0, 1) for _ in theta]
        results = []
        for sign in (1, -1):
            candidate = [value + sign * self.sigma * noise
                         for value, noise in zip(theta, epsilon)]
            try:
                # The callback must build a fresh search tree, predictor state and
                # RNG per invocation; never share a search tree between arms.
                receipt = self.run_root(candidate, target, seed, self.root_budget)
            except Exception:
                # An exception gives no trustworthy usage count. Halt until reviewed.
                self.faulted = True
                raise
            if not isinstance(receipt, dict) or not isinstance(receipt.get("prediction_calls"), int) or isinstance(receipt.get("prediction_calls"), bool) or not 0 <= receipt["prediction_calls"] <= self.root_budget:
                self.faulted = True
                raise ValueError("run_root must return a valid prediction_calls count")
            self.used += receipt["prediction_calls"]
            if not isinstance(receipt.get("solved"), bool) or not isinstance(receipt.get("stop_reason"), str):
                self.faulted = True
                raise ValueError("run_root must report actual stock closure and stop_reason")
            results.append(receipt)
            if receipt["stop_reason"] in ("time_limit", "error"):
                break
        record = {"target": target, "seed": seed, "epsilon": epsilon,
                  "arms": results, "prediction_calls": sum(item["prediction_calls"] for item in results),
                  "censored": len(results) != 2 or any(item["stop_reason"] in ("time_limit", "error") for item in results)}
        self.pairs.append(record)
        if record["censored"]:
            return None
        delta = int(results[0]["solved"]) - int(results[1]["solved"])
        record["reward_difference"] = delta
        return [delta * noise / (2 * self.sigma) for noise in epsilon]

    def step(self, theta, target_seeds):
        gradients = []
        for target, seed in target_seeds:
            gradient = self.pair(theta, target, seed)
            if gradient is not None:
                gradients.append(gradient)
        if not gradients:
            return list(theta), {"usable_pairs": 0, "prediction_calls": self.used}
        updated = [value + self.learning_rate * sum(gradient[i] for gradient in gradients) / len(gradients)
                   for i, value in enumerate(theta)]
        return updated, {"usable_pairs": len(gradients), "prediction_calls": self.used}


class SessionPairedFeedback:
    """Use the durable two-arm reservation for every perturbation comparison."""
    def __init__(self, session, value_factory, sigma, learning_rate, perturbation_seed,
                 horizon=1, max_iterations=500, time_limit_seconds=3600):
        from .runner import ApprovedSession, _validate_run_options
        if not isinstance(session, ApprovedSession):
            raise ValueError("an approved durable session is required")
        if not callable(value_factory):
            raise ValueError("value_factory must construct independent evaluators")
        for name, value in (("sigma", sigma), ("learning_rate", learning_rate)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        if isinstance(perturbation_seed, bool) or not isinstance(perturbation_seed, int):
            raise ValueError("perturbation_seed must be an integer")
        _validate_run_options(horizon, max_iterations, time_limit_seconds)
        self.session = session
        self.value_factory = value_factory
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.random = random.Random(perturbation_seed)
        self.perturbation_seed = perturbation_seed
        self.horizon = horizon
        self.max_iterations = max_iterations
        self.time_limit_seconds = time_limit_seconds
        self.pairs = []
        self.faulted = False

    def pair(self, theta, target, seed):
        if self.faulted:
            raise FeedbackLimitReached("feedback halted after an unaccounted root call")
        if not theta or any(isinstance(x, bool) or not isinstance(x, (int, float)) or
                            not math.isfinite(x) for x in theta):
            raise ValueError("theta must be a nonempty finite vector")
        epsilon = [self.random.gauss(0, 1) for _ in theta]
        candidates = [[value + sign * self.sigma * noise for value, noise in zip(theta, epsilon)]
                      for sign in (1, -1)]
        trial_id = f"dfl-{self.perturbation_seed}-{len(self.pairs)}"
        try:
            evaluators = [self.value_factory(candidate) for candidate in candidates]
            plus, minus = self.session.run_pair(
                target, seed, trial_id, evaluators, horizon=self.horizon,
                max_iterations=self.max_iterations, time_limit_seconds=self.time_limit_seconds)
        except BaseException:
            self.faulted = True
            raise
        arms = [arm for arm in (plus, minus) if arm is not None]
        if any(not isinstance(arm.get("solved"), bool) or not isinstance(arm.get("stop_reason"), str)
               for arm in arms):
            self.faulted = True
            raise ValueError("root receipts must report actual stock closure and stop_reason")
        censored = len(arms) != 2 or any(arm["stop_reason"] in ("time_limit", "error") for arm in arms)
        record = {"target": target, "seed": seed, "trial_id": trial_id,
                  "epsilon": epsilon, "arms": arms, "censored": censored,
                  "prediction_calls": sum(arm["prediction_calls"] for arm in arms)}
        self.pairs.append(record)
        if censored:
            return None
        delta = int(plus["solved"]) - int(minus["solved"])
        record["reward_difference"] = delta
        return [delta * noise / (2 * self.sigma) for noise in epsilon]

    def step(self, theta, target_seeds):
        gradients = []
        for target, seed in target_seeds:
            gradient = self.pair(theta, target, seed)
            if gradient is not None:
                gradients.append(gradient)
        if gradients:
            theta = [value + self.learning_rate * sum(gradient[i] for gradient in gradients) / len(gradients)
                     for i, value in enumerate(theta)]
        return list(theta), {"usable_pairs": len(gradients),
                             "prediction_calls": self.session.used,
                             "reserved_calls": self.session.reserved}
