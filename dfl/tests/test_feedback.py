import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfl_stage1.feedback import FeedbackLimitReached, PairedRootFeedback


class FeedbackTests(unittest.TestCase):
    def test_pair_same_target_seed_isolated_calls_and_exact_gradient(self):
        calls = []
        def run(theta, target, seed, budget):
            calls.append((tuple(theta), target, seed, budget))
            return {"solved": theta[0] > 0, "prediction_calls": 3,
                    "stop_reason": "first_solution" if theta[0] > 0 else "budget_exhausted"}
        feedback = PairedRootFeedback(5, 10, 0.5, 0.1, run, 42)
        gradient = feedback.pair([0, 1], "target", 7)
        epsilon = feedback.pairs[0]["epsilon"]
        self.assertEqual(len(calls), 2)
        self.assertEqual([item[1:] for item in calls], [("target", 7, 5)] * 2)
        for plus, minus, original, noise in zip(calls[0][0], calls[1][0], [0, 1], epsilon):
            self.assertAlmostEqual(plus, original + 0.5 * noise)
            self.assertAlmostEqual(minus, original - 0.5 * noise)
        self.assertEqual(gradient, [feedback.pairs[0]["reward_difference"] * noise for noise in epsilon])
        self.assertEqual(feedback.used, 6)
        with self.assertRaises(FeedbackLimitReached):
            feedback.pair([0, 1], "other", 8)
        self.assertEqual(len(calls), 2)

    def test_time_censor_and_no_feedback_gradient(self):
        calls = []
        def run(theta, target, seed, budget):
            calls.append(1)
            return {"solved": False, "prediction_calls": 2, "stop_reason": "time_limit"}
        feedback = PairedRootFeedback(4, 8, 1, 0.1, run, 0)
        self.assertIsNone(feedback.pair([1], "x", 0))
        self.assertEqual(len(calls), 1)
        self.assertEqual(feedback.used, 2)
        self.assertTrue(feedback.pairs[0]["censored"])
        with self.assertRaises(FeedbackLimitReached):
            feedback.pair([1], "x", 1)

    def test_step_averages_complete_pairs_and_caps_total(self):
        calls = []
        def run(theta, target, seed, budget):
            calls.append((target, seed))
            return {"solved": theta[0] > 0, "prediction_calls": budget,
                    "stop_reason": "budget_exhausted"}
        feedback = PairedRootFeedback(1, 4, 1, 0.1, run, 1)
        new_theta, stats = feedback.step([0], [("a", 11), ("b", 12)])
        self.assertEqual(stats["usable_pairs"], 2)
        self.assertEqual(stats["prediction_calls"], 4)
        self.assertEqual(len(calls), 4)
        self.assertAlmostEqual(new_theta[0], 0.1 * sum(
            pair["reward_difference"] * pair["epsilon"][0] / 2 for pair in feedback.pairs) / 2)

    def test_invalid_receipt_does_not_start_second_arm(self):
        calls = []
        def run(theta, target, seed, budget):
            calls.append(1)
            return {"solved": True, "prediction_calls": 7, "stop_reason": "first_solution"}
        feedback = PairedRootFeedback(5, 10, 1, 0.1, run, 0)
        with self.assertRaises(ValueError):
            feedback.pair([0], "x", 1)
        self.assertEqual(len(calls), 1)
        self.assertTrue(feedback.faulted)
        with self.assertRaises(FeedbackLimitReached):
            feedback.pair([0], "x", 2)

    def test_invalid_hyperparameters(self):
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                PairedRootFeedback(bad, 10, 1, 0.1, lambda *args: {}, 0)
        for bad in (0, -1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                PairedRootFeedback(1, 10, bad, 0.1, lambda *args: {}, 0)


if __name__ == "__main__":
    unittest.main()
