from collections import defaultdict
from iala.models import LearnerProfile, Topic
from iala.probability_engine.service import ProbabilityService, clamp


class RoadmapOptimizer:
    def __init__(self, probability: ProbabilityService): self.probability = probability

    def analyze(self, topics: list[Topic], profile: LearnerProfile, mastery: dict[str, float] | None = None) -> list[dict]:
        mastery = mastery or {}; by_id = {topic.topic_id: topic for topic in topics}
        depth = self._depths(topics)
        base_hours = sum(topic.estimated_hours for topic in topics) or 1
        for topic in topics:
            prereq_scores = [mastery.get(dep, .60) for dep in topic.dependencies if dep in by_id]
            prerequisite_readiness = sum(prereq_scores) / len(prereq_scores) if prereq_scores else .75
            learner_factor = {"beginner": .45, "intermediate": .70, "advanced": .85}.get(profile.current_level.lower(), .55)
            normalized_difficulty = clamp(.45 * ((topic.difficulty - 1) / 4) + .15 * min(1, len(topic.prerequisites) / 3) + .20 * min(1, topic.estimated_hours / 12) + .10 * (1 - learner_factor) + .10 * min(1, depth[topic.topic_id] / 5))
            initial_hours = profile.available_hours * topic.estimated_hours / base_hours
            success, factors = self.probability.conditional_success(initial_hours, topic.estimated_hours, normalized_difficulty, prerequisite_readiness, learner_factor, mastery.get(topic.topic_id, profile.prior_performance))
            yield_data = {"topic": topic.to_dict(), "normalized_difficulty": round(normalized_difficulty, 4), "prerequisite_readiness": round(prerequisite_readiness, 4), "success_probability": success, "risk": self.probability.risk_level(success), "factors": factors, "dependency_depth": depth[topic.topic_id]}
            yield yield_data

    def optimize(self, topics: list[Topic], profile: LearnerProfile, mastery: dict[str, float] | None = None) -> dict:
        analysis = list(self.analyze(topics, profile, mastery))
        required, available = sum(x["topic"]["estimated_hours"] for x in analysis), profile.available_hours
        active = [x for x in analysis if not (x["topic"]["optional"] and required > available)]
        weights = [x["topic"]["estimated_hours"] * (1 + (1 - x["success_probability"])) for x in active]
        total_weight = sum(weights) or 1
        for item, weight in zip(active, weights):
            allocation = available * weight / total_weight
            item["allocated_hours"] = round(allocation, 2)
            item["time_change_hours"] = round(allocation - item["topic"]["estimated_hours"], 2)
            item["decision"] = self._decision(item, mastery or {})
            item["explanation"] = f"{item['risk']} risk: difficulty {item['topic']['difficulty']}/5, prerequisite readiness {item['prerequisite_readiness']:.0%}, and model-estimated success {item['success_probability']:.0%}. {item['decision']}"
        plans = self.compare_plans(active, available)
        return {"topics": active, "original_required_hours": round(required, 2), "available_hours": available, "capacity_warning": required > available, "omitted_optional_topics": [x["topic"]["title"] for x in analysis if x not in active], "plans": plans, "recommended_plan": max(plans, key=lambda plan: plan["expected_outcome"])["name"]}

    def compare_plans(self, analysis: list[dict], available: float) -> list[dict]:
        total_required = sum(x["topic"]["estimated_hours"] for x in analysis) or 1
        base_success = sum(x["success_probability"] for x in analysis) / max(1, len(analysis))
        plans = [("Balanced", 1.0, .00), ("Fast", .85, -.06), ("Practice-heavy", 1.15, .06)]
        results = []
        for name, intensity, uplift in plans:
            completion = clamp((available / (total_required * intensity)) * base_success + uplift)
            expected = self.probability.expected_value([(100, completion), (35, 1 - completion)])
            results.append({"name": name, "estimated_hours": round(total_required * intensity, 1), "completion_probability": round(completion, 4), "expected_outcome": expected, "risk": self.probability.risk_level(completion)})
        return results

    @staticmethod
    def _depths(topics: list[Topic]) -> dict[str, int]:
        parents = {topic.topic_id: topic.dependencies for topic in topics}; memo = {}
        def visit(node, path=()):
            if node in memo: return memo[node]
            if node in path: return 0
            memo[node] = max((visit(parent, path + (node,)) + 1 for parent in parents.get(node, []) if parent in parents), default=0)
            return memo[node]
        return {topic.topic_id: visit(topic.topic_id) for topic in topics}

    def _decision(self, item: dict, mastery: dict[str, float]) -> str:
        probability = item["success_probability"]
        if probability >= .80: return "Ready to progress; keep revision light."
        if probability >= .60: return "Add moderate practice before progressing."
        if probability >= .40: return "Add revision and practice; give this topic more study time."
        return "Revisit prerequisites and delay dependent topics until remedial practice is complete."
