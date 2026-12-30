"""Deterministic, transparent probability model. No LLM calculations occur here."""
from dataclasses import dataclass
from math import comb
from typing import Iterable


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class ProbabilityService:
    risk_thresholds: dict[str, float]

    def conditional_success(
        self, allocated_hours: float, required_hours: float, normalized_difficulty: float,
        prerequisite_readiness: float, learner_level_factor: float = 0.5,
        previous_performance: float = 0.5,
    ) -> tuple[float, dict[str, float]]:
        """Estimate P(success | time, difficulty, prerequisites).

        Weighted transparent score: 0.35*time coverage + 0.25*(1-difficulty)
        + 0.20*prerequisite readiness + 0.10*level fit + 0.10*prior performance.
        """
        time_coverage = clamp(allocated_hours / required_hours) if required_hours > 0 else 1.0
        factors = {
            "time_coverage": time_coverage, "difficulty_ease": 1 - clamp(normalized_difficulty),
            "prerequisite_readiness": clamp(prerequisite_readiness),
            "learner_level_fit": clamp(learner_level_factor), "previous_performance": clamp(previous_performance),
        }
        probability = sum(value * weight for value, weight in zip(factors.values(), (.35, .25, .20, .10, .10)))
        return round(clamp(probability), 4), factors

    def risk_level(self, success_probability: float) -> str:
        if success_probability >= self.risk_thresholds["low"]: return "Low"
        if success_probability >= self.risk_thresholds["moderate"]: return "Moderate"
        if success_probability >= self.risk_thresholds["high"]: return "High"
        return "Very High"

    def bayes_update(self, prior: float, score: int, total: int) -> tuple[float, dict[str, float]]:
        """Bayes update using calibrated likelihoods P(score|mastery) vs P(score|not mastery)."""
        if total <= 0 or not 0 <= score <= total: raise ValueError("score must be between 0 and total")
        accuracy = score / total
        likelihood_mastery = clamp(0.20 + .75 * accuracy, .01, .99)
        likelihood_not_mastery = clamp(0.80 - .65 * accuracy, .01, .99)
        evidence = likelihood_mastery * prior + likelihood_not_mastery * (1 - prior)
        posterior = (likelihood_mastery * prior) / evidence
        return round(clamp(posterior), 4), {
            "prior": round(prior, 4), "accuracy": round(accuracy, 4),
            "likelihood_given_mastery": round(likelihood_mastery, 4),
            "likelihood_given_not_mastery": round(likelihood_not_mastery, 4), "evidence": round(evidence, 4),
        }

    @staticmethod
    def binomial_exact(n: int, k: int, p: float) -> float:
        if n < 0 or not 0 <= k <= n or not 0 <= p <= 1: raise ValueError("invalid binomial parameters")
        return comb(n, k) * p ** k * (1 - p) ** (n - k)

    def binomial_at_least(self, n: int, k: int, p: float) -> float:
        return round(sum(self.binomial_exact(n, x, p) for x in range(k, n + 1)), 6)

    @staticmethod
    def expected_correct(n: int, p: float) -> float:
        if n < 0 or not 0 <= p <= 1: raise ValueError("invalid expected value parameters")
        return round(n * p, 4)

    @staticmethod
    def expected_value(outcomes: Iterable[tuple[float, float]]) -> float:
        outcomes = list(outcomes)
        if not outcomes or any(not 0 <= probability <= 1 for _, probability in outcomes):
            raise ValueError("outcomes must be non-empty with probabilities in [0, 1]")
        return round(sum(outcome * probability for outcome, probability in outcomes), 4)
