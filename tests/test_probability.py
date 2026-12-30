import unittest
from iala.probability_engine import ProbabilityService


P = ProbabilityService({"low": .8, "moderate": .6, "high": .4})


class ProbabilityTests(unittest.TestCase):
    def test_conditional_probability_is_deterministic_and_bounded(self):
        p, factors = P.conditional_success(6, 8, .7, .6)
        self.assertEqual(p, P.conditional_success(6, 8, .7, .6)[0]); self.assertTrue(0 <= p <= 1); self.assertEqual(factors["time_coverage"], .75)

    def test_bayes_moves_up_for_perfect_quiz_and_down_for_zero(self):
        self.assertGreater(P.bayes_update(.6, 10, 10)[0], .6)
        self.assertLess(P.bayes_update(.6, 0, 10)[0], .6)

    def test_binomial(self):
        self.assertAlmostEqual(P.binomial_exact(10, 7, .7), .266827932, places=8)
        self.assertGreater(P.binomial_at_least(10, 7, .7), P.binomial_exact(10, 7, .7))
        self.assertEqual(P.expected_correct(10, .7), 7)

    def test_expected_value_and_risk(self):
        self.assertEqual(P.expected_value([(100, .7), (0, .3)]), 70)
        self.assertEqual(P.risk_level(.8), "Low"); self.assertEqual(P.risk_level(.39), "Very High")

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): P.binomial_exact(2, 3, .5)
        with self.assertRaises(ValueError): P.bayes_update(.5, 3, 2)
