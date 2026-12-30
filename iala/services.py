from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Callable

from iala.database import Database
from iala.llm import OllamaRoadmapClient
from iala.llm.incremental import generate_incremental
from iala.models import LearnerProfile, Topic
from iala.probability_engine import ProbabilityService
from iala.roadmap import RoadmapOptimizer


class IALAService:
    """
    Main application service.
    """

    DISCLAIMER = (
        "All probabilities are model-estimated from transparent "
        "application assumptions, not empirical predictions of "
        "real-world learner success."
    )

    CUSTOM_TODO_WEEK = -1
    WEEKS_PER_MODULE = 2

    def __init__(self, db, llm, probability):
        self.db = db
        self.llm = llm
        self.probability = probability
        self.optimizer = RoadmapOptimizer(probability)

    # ================================================================
    # CREATE ROADMAP
    # ================================================================

    def create_roadmap(
        self,
        profile: LearnerProfile,
        user_id: int | None = None,
        parent_roadmap_id: int | None = None,
        knowledge_state: dict[str, float] | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]:

        topics, source, learner_analysis, prerequisite_map = (
            generate_incremental(
                self.llm,
                profile,
                knowledge_state=knowledge_state,
                progress_callback=progress_callback,
            )
        )

        optimized = self.optimizer.optimize(topics, profile, mastery=knowledge_state)

        curriculum = self._build_curriculum(
            topics,
            profile,
            learner_analysis=learner_analysis,
            prerequisite_map=prerequisite_map,
        )

        adaptation_notice = None
        if parent_roadmap_id:
            weak_topics = [
                str(k) for k, v in (knowledge_state or {}).items()
                if isinstance(v, (int, float)) and v < 0.70
            ]
            strong_topics = [
                str(k) for k, v in (knowledge_state or {}).items()
                if isinstance(v, (int, float)) and v >= 0.75
            ]

            notice_parts = []
            if weak_topics:
                sample_weak = ", ".join(weak_topics[:3])
                notice_parts.append(
                    f"Allocated additional study hours and added remedial practice tasks for weak concepts ({sample_weak})"
                )
            if strong_topics:
                sample_strong = ", ".join(strong_topics[:3])
                notice_parts.append(
                    f"Accelerated pacing and compacted revision on demonstrated masteries ({sample_strong})"
                )
            if not notice_parts:
                notice_parts.append(
                    "Re-optimized study hours, risk parameters, and difficulty sequencing based on recent quiz performances."
                )

            adaptation_notice = " • ".join(notice_parts)
            curriculum["adaptation_notice"] = adaptation_notice

        original_roadmap = [topic.to_dict() for topic in topics]

        roadmap_id = self.db.create_roadmap(
            profile=profile.to_dict(),
            source=source,
            original=original_roadmap,
            optimized=optimized,
            curriculum=curriculum,
            user_id=user_id,
            parent_roadmap_id=parent_roadmap_id,
        )

        todos = []

        if user_id is not None:
            todos = self._auto_generate_todos(
                roadmap_id=roadmap_id,
                user_id=user_id,
                curriculum=curriculum,
                start_date=date.today(),
            )
            if todos:
                self.db.create_todos_bulk(
                    roadmap_id=roadmap_id,
                    user_id=user_id,
                    todos=todos,
                )

        raw_todos = (
            self.db.get_todos(roadmap_id=roadmap_id, user_id=user_id)
            if user_id is not None
            else []
        )

        return {
            "roadmap_id": roadmap_id,
            "profile": profile.to_dict(),
            "source": source,
            "original_roadmap": original_roadmap,
            "curriculum": curriculum,
            "optimized": optimized,
            "adaptation_notice": adaptation_notice,
            "learner_analysis": learner_analysis,
            "prerequisite_map": prerequisite_map,
            "todos": raw_todos,
            "disclaimer": self.DISCLAIMER,
        }

    # ================================================================
    # GET LATEST ROADMAP
    # ================================================================

    def get_latest_roadmap(self, user_id: int) -> dict[str, Any] | None:

        latest_id = self.db.get_latest_roadmap_id(user_id)
        if latest_id is None:
            return None

        record = self.get_roadmap(latest_id, user_id=user_id)
        if not record:
            return None

        curriculum = record.get("curriculum") or {}
        todos = self.db.get_todos(roadmap_id=record["id"], user_id=user_id)

        avg, attempted, passed = self.db.get_module_average(
            record["id"],
            total_modules_expected=self._module_count(curriculum),
        )

        return {
            "roadmap_id": record["id"],
            "parent_roadmap_id": record.get("parent_roadmap_id"),
            "profile": record["profile"],
            "source": record["source"],
            "original_roadmap": record["original"],
            "curriculum": curriculum,
            "optimized": record["optimized"],
            "learner_analysis": curriculum.get("learner_analysis", {}),
            "prerequisite_map": curriculum.get("prerequisite_map", {}),
            "todos": todos,
            "module_stats": {
                "average": avg,
                "modules_attempted": attempted,
                "modules_passed": passed,
                "total_modules": self._module_count(curriculum),
            },
            "disclaimer": self.DISCLAIMER,
        }

    # ================================================================
    # AUTO-GENERATE TODOS (one per 2 weeks / module)
    # ================================================================

    def _auto_generate_todos(
        self,
        roadmap_id: int,
        user_id: int,
        curriculum: dict[str, Any] | None,
        start_date: date,
    ) -> list[dict[str, Any]]:

        if not curriculum:
            return []

        weeks = curriculum.get("weeks") or []
        if not isinstance(weeks, list):
            return []

        sorted_weeks = sorted(
            [w for w in weeks if isinstance(w, dict)],
            key=lambda w: int(w.get("week_number", 0) or 0),
        )
        if not sorted_weeks:
            return []

        todos = []
        module_index = 1

        for i in range(0, len(sorted_weeks), self.WEEKS_PER_MODULE):

            module_weeks = sorted_weeks[i : i + self.WEEKS_PER_MODULE]

            week_numbers = [
                int(w.get("week_number", 0) or 0) for w in module_weeks
            ]
            week_titles = [
                str(w.get("week_title") or w.get("title") or "").strip()
                for w in module_weeks
            ]

            if len(week_numbers) == 1:
                week_label = f"Week {week_numbers[0]}"
            else:
                week_label = f"Weeks {week_numbers[0]}-{week_numbers[-1]}"

            topic_preview = ", ".join(t for t in week_titles[:2] if t) or "Learning module"

            due_date = (
                start_date
                + timedelta(days=module_index * self.WEEKS_PER_MODULE * 7)
            ).isoformat()

            todos.append(
                {
                    "week_number": module_index,
                    "title": f"Module {module_index} — {week_label}: {topic_preview}",
                    "due_date": due_date,
                    "status": "pending",
                }
            )

            module_index += 1

        return todos

    # ================================================================
    # REGROUP / BACKFILL
    # ================================================================

    def regroup_todos(self, roadmap_id: int, user_id: int) -> list[dict[str, Any]]:

        if not self.db.roadmap_belongs_to_user(roadmap_id, user_id):
            raise LookupError("roadmap not found")

        record = self.db.get_roadmap(roadmap_id, user_id=user_id)
        if not record:
            raise LookupError("roadmap not found")

        curriculum = record.get("curriculum") or {}

        with self.db.connection() as conn:
            conn.execute(
                """
                DELETE FROM todos
                WHERE roadmap_id = ?
                  AND user_id = ?
                  AND week_number > 0
                """,
                (roadmap_id, user_id),
            )

        new_todos = self._auto_generate_todos(
            roadmap_id=roadmap_id,
            user_id=user_id,
            curriculum=curriculum,
            start_date=date.today(),
        )

        if new_todos:
            self.db.create_todos_bulk(
                roadmap_id=roadmap_id, user_id=user_id, todos=new_todos,
            )

        return self.db.get_todos(roadmap_id=roadmap_id, user_id=user_id)

    def backfill_todos(self, roadmap_id: int, user_id: int) -> list[dict[str, Any]]:

        existing = self.db.get_todos(roadmap_id=roadmap_id, user_id=user_id)
        if existing:
            return existing

        record = self.db.get_roadmap(roadmap_id, user_id=user_id)
        if not record:
            raise LookupError("roadmap not found")

        curriculum = record.get("curriculum")

        todos = self._auto_generate_todos(
            roadmap_id=roadmap_id,
            user_id=user_id,
            curriculum=curriculum,
            start_date=date.today(),
        )
        if not todos:
            return []

        self.db.create_todos_bulk(
            roadmap_id=roadmap_id, user_id=user_id, todos=todos,
        )

        return self.db.get_todos(roadmap_id=roadmap_id, user_id=user_id)

    # ================================================================
    # TODO READ / WRITE
    # ================================================================

    def list_todos(self, roadmap_id: int, user_id: int) -> list[dict[str, Any]]:

        if not self.db.roadmap_belongs_to_user(roadmap_id, user_id):
            raise LookupError("roadmap not found")

        return self.db.get_todos(roadmap_id=roadmap_id, user_id=user_id)

    def add_custom_todo(
        self,
        roadmap_id: int,
        user_id: int,
        title: str,
        due_date: str | None = None,
    ) -> dict[str, Any]:

        title = str(title or "").strip()
        if not title:
            raise ValueError("title is required")
        if len(title) > 200:
            title = title[:200]

        if not self.db.roadmap_belongs_to_user(roadmap_id, user_id):
            raise LookupError("roadmap not found")

        clean_due: str | None = None
        if due_date is not None:
            raw = str(due_date).strip()
            if raw:
                try:
                    clean_due = date.fromisoformat(raw).isoformat()
                except ValueError:
                    raise ValueError("due_date must be ISO format yyyy-mm-dd")

        inserted = self.db.create_todos_bulk(
            roadmap_id=roadmap_id,
            user_id=user_id,
            todos=[{
                "week_number": self.CUSTOM_TODO_WEEK,
                "title": title,
                "due_date": clean_due,
                "status": "pending",
            }],
        )
        if inserted <= 0:
            raise RuntimeError("failed to create custom todo")

        all_todos = self.db.get_todos(roadmap_id=roadmap_id, user_id=user_id)
        custom = [t for t in all_todos if t["week_number"] == self.CUSTOM_TODO_WEEK]
        if not custom:
            raise RuntimeError("failed to create custom todo")

        return max(custom, key=lambda t: t["id"])

    def update_todo(self, todo_id: int, status: str, user_id: int) -> dict[str, Any]:

        updated = self.db.update_todo_status(
            todo_id=todo_id, status=status, user_id=user_id,
        )
        if not updated:
            raise LookupError("todo not found")

        todo = self.db.get_todo(todo_id, user_id=user_id)
        if not todo:
            raise LookupError("todo not found")
        return todo

    def remove_todo(self, todo_id: int, user_id: int) -> None:

        deleted = self.db.delete_todo(todo_id, user_id=user_id)
        if not deleted:
            raise LookupError("todo not found")

    # ================================================================
    # MODULE HELPERS
    # ================================================================

    def _module_count(self, curriculum: dict[str, Any] | None) -> int:
        if not curriculum:
            return 0
        weeks = curriculum.get("weeks") or []
        if not isinstance(weeks, list):
            return 0
        count = 0
        for _ in range(0, len(weeks), self.WEEKS_PER_MODULE):
            count += 1
        return count

    def module_weeks(
        self, roadmap_id: int, user_id: int, module_index: int,
    ) -> list[dict[str, Any]]:

        record = self.db.get_roadmap(roadmap_id, user_id=user_id)
        if not record:
            raise LookupError("roadmap not found")

        curriculum = record.get("curriculum") or {}
        weeks = curriculum.get("weeks") or []

        sorted_weeks = sorted(
            [w for w in weeks if isinstance(w, dict)],
            key=lambda w: int(w.get("week_number", 0) or 0),
        )

        start = (module_index - 1) * self.WEEKS_PER_MODULE
        end = start + self.WEEKS_PER_MODULE
        return sorted_weeks[start:end]

    def module_stats(self, roadmap_id: int, user_id: int) -> dict[str, Any]:
        """
        Return average success rate + counts for the given roadmap.
        """
        record = self.db.get_roadmap(roadmap_id, user_id=user_id)
        if not record:
            raise LookupError("roadmap not found")

        curriculum = record.get("curriculum") or {}
        total = self._module_count(curriculum)

        avg, attempted, passed = self.db.get_module_average(
            roadmap_id,
            total_modules_expected=total,
        )

        return {
            "average": avg,
            "modules_attempted": attempted,
            "modules_passed": passed,
            "total_modules": total,
            "all_attempted": attempted >= total and total > 0,
            "passed_avg": avg >= 0.75,
        }

    def record_module_attempt(
        self,
        roadmap_id: int,
        module_index: int,
        score: int,
        total: int,
        user_id: int | None = None,
    ) -> dict[str, Any]:
        """
        Store a module attempt and return the updated stats.
        """
        if total <= 0:
            raise ValueError("total must be greater than zero")

        self.db.record_module_attempt(
            roadmap_id=roadmap_id,
            module_index=module_index,
            score=score,
            total=total,
            user_id=user_id,
        )

        return self.module_stats(roadmap_id, user_id or 0) if user_id else {}

    # ================================================================
    # BUILD CURRICULUM
    # ================================================================

    def _build_curriculum(self, topics, profile, learner_analysis=None, prerequisite_map=None):

        weeks = []
        for topic in topics:
            week_number = getattr(topic, "week_number", None)
            week_title = (
                getattr(topic, "week_title", None)
                or getattr(topic, "title", "Learning Week")
            )
            description = getattr(topic, "description", "")
            difficulty = getattr(topic, "difficulty", None)
            prerequisites = list(getattr(topic, "prerequisites", []) or [])
            learning_objectives = list(getattr(topic, "learning_objectives", []) or [])
            resources = list(getattr(topic, "resources", []) or [])
            days = list(getattr(topic, "days", []) or [])
            dependencies = list(getattr(topic, "dependencies", []) or [])

            phase = None
            for d in days:
                if isinstance(d, dict) and d.get("phase"):
                    phase = d.get("phase")
                    break

            week = {
                "week_number": week_number,
                "week_title": week_title,
                "goal": description,
                "difficulty": difficulty,
                "prerequisites": prerequisites,
                "dependency_weeks": dependencies,
                "dependencies": dependencies,
                "learning_objectives": learning_objectives,
                "resources": resources,
                "days": days,
            }
            if phase:
                week["phase"] = phase
            weeks.append(week)

        weeks.sort(
            key=lambda item: (
                item["week_number"]
                if item["week_number"] is not None
                else 999999
            )
        )

        return {
            "duration_days": profile.duration_days,
            "weeks": weeks,
            "learner_analysis": learner_analysis or {},
            "prerequisite_map": prerequisite_map or {"graph": []},
        }

    # ================================================================
    # GET ROADMAP
    # ================================================================

    def get_roadmap(self, roadmap_id: int, user_id: int | None = None):
        record = self.db.get_roadmap(roadmap_id, user_id=user_id)
        if not record:
            return None

        curriculum = record.get("curriculum")
        if not curriculum:
            topics = [Topic(**raw) for raw in record.get("original", [])]
            profile_data = dict(record.get("profile", {}))
            profile_data.pop("available_hours", None)
            try:
                profile = LearnerProfile(**profile_data)
                curriculum = self._build_curriculum(topics, profile)
            except (TypeError, ValueError):
                curriculum = {
                    "duration_days": None,
                    "weeks": [],
                    "learner_analysis": {},
                    "prerequisite_map": {"graph": []},
                }

        if isinstance(curriculum, dict):
            curriculum.setdefault("learner_analysis", {})
            curriculum.setdefault("prerequisite_map", {"graph": []})

        return {**record, "curriculum": curriculum}

    # ================================================================
    # SUBMIT QUIZ
    # ================================================================

    def submit_quiz(
        self,
        roadmap_id: int,
        topic_id: str,
        score: int,
        total: int,
        pass_mark: int = 70,
        user_id: int | None = None,
    ) -> dict[str, Any]:

        if total <= 0:
            raise ValueError("total must be greater than zero")
        if score < 0 or score > total:
            raise ValueError("score must be between 0 and total")
        if pass_mark < 0 or pass_mark > 100:
            raise ValueError("pass_mark must be between 0 and 100")

        record = self.db.get_roadmap(roadmap_id, user_id=user_id)
        if not record:
            raise LookupError("roadmap not found")

        topics = [Topic(**raw) for raw in record["original"]]
        topic_map = {topic.topic_id: topic for topic in topics}
        if topic_id not in topic_map:
            raise ValueError("topic is not part of this roadmap")

        prior = float(record["mastery"].get(topic_id, 0.5))
        posterior, bayes = self.probability.bayes_update(prior, score, total)
        expected_p = prior

        passing_score = int(total * pass_mark / 100)
        passing_score = max(0, min(total, passing_score))

        binomial = {
            "probability_exact_score": self.probability.binomial_exact(total, score, expected_p),
            "probability_at_least_score": self.probability.binomial_at_least(total, score, expected_p),
            "probability_of_passing": self.probability.binomial_at_least(total, passing_score, expected_p),
            "expected_correct": self.probability.expected_correct(total, expected_p),
        }

        mastery = dict(record["mastery"])
        mastery[topic_id] = posterior

        profile_data = dict(record["profile"])
        profile_data.pop("available_hours", None)
        profile = LearnerProfile(**profile_data)

        optimized = self.optimizer.optimize(topics, profile, mastery)

        if posterior >= 0.80:
            status = "Ready"
        elif posterior >= 0.60:
            status = "Needs Practice"
        else:
            status = "Needs Revision"

        reason = (
            f"Quiz {score}/{total} changed mastery "
            f"from {prior:.0%} to {posterior:.0%}; {status}."
        )

        self.db.record_quiz(
            roadmap_id=roadmap_id,
            topic_id=topic_id,
            score=score,
            total=total,
            binomial=binomial,
            prior=prior,
            posterior=posterior,
            optimized=optimized,
            reason=reason,
        )

        curriculum = self._build_curriculum(topics, profile)
        if isinstance(record.get("curriculum"), dict):
            old_c = record["curriculum"]
            curriculum["learner_analysis"] = old_c.get("learner_analysis", {})
            curriculum["prerequisite_map"] = old_c.get(
                "prerequisite_map", {"graph": []}
            )

        return {
            "roadmap_id": roadmap_id,
            "topic_id": topic_id,
            "score": score,
            "total": total,
            "pass_mark": pass_mark,
            "prior_mastery": prior,
            "posterior_mastery": posterior,
            "bayes": bayes,
            "binomial": binomial,
            "topic_status": status,
            "adaptation_reason": reason,
            "optimized": optimized,
            "curriculum": curriculum,
            "disclaimer": self.DISCLAIMER,
        }