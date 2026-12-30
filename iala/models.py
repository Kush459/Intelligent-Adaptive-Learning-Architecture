from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class LearnerProfile:
    """
    Represents the learner's goal, current ability, available study capacity,
    and prior knowledge.

    This model remains compatible with the existing probability engine and
    roadmap optimizer.
    """

    subject: str
    current_level: str
    target_level: str
    study_hours_per_day: float
    duration_days: int
    preferences: list[str] = field(default_factory=list)
    prior_knowledge: list[str] = field(default_factory=list)
    prior_performance: float = 0.5

    @property
    def available_hours(self) -> float:
        """Total study capacity available during the learning period."""
        return self.study_hours_per_day * self.duration_days

    def to_dict(self) -> dict[str, Any]:
        """Convert the learner profile into a JSON/database-friendly dict."""
        return asdict(self) | {
            "available_hours": self.available_hours
        }


@dataclass
class Resource:
    """
    A learning resource attached to a specific subtopic.

    Resources are intentionally linked to the exact subtopic instead of being
    generic resources for the entire roadmap.
    """

    title: str
    type: str
    url: str
    purpose: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Subtopic:
    """
    Smallest meaningful learning unit in the detailed curriculum.
    """

    subtopic_id: str
    title: str
    description: str
    estimated_hours: float
    learning_objectives: list[str] = field(default_factory=list)
    resources: list[Resource] = field(default_factory=list)
    practice_tasks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtopic_id": self.subtopic_id,
            "title": self.title,
            "description": self.description,
            "estimated_hours": self.estimated_hours,
            "learning_objectives": self.learning_objectives,
            "resources": [
                resource.to_dict()
                if isinstance(resource, Resource)
                else resource
                for resource in self.resources
            ],
            "practice_tasks": self.practice_tasks,
        }


@dataclass
class LearningDay:
    """
    Represents one planned study day.

    Every roadmap day can contain multiple subtopics and one checkpoint.
    """

    day_number: int
    title: str
    goal: str
    subtopics: list[Subtopic] = field(default_factory=list)
    checkpoint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "day_number": self.day_number,
            "title": self.title,
            "goal": self.goal,
            "subtopics": [
                subtopic.to_dict()
                if isinstance(subtopic, Subtopic)
                else subtopic
                for subtopic in self.subtopics
            ],
            "checkpoint": self.checkpoint,
        }


@dataclass
class LearningWeek:
    """
    Represents a curriculum week.

    A week contains several learning days and maintains dependency/context
    information for the roadmap.
    """

    week_number: int
    week_title: str
    goal: str
    difficulty: int
    prerequisites: list[str] = field(default_factory=list)
    dependency_weeks: list[int] = field(default_factory=list)
    learning_objectives: list[str] = field(default_factory=list)
    resources: list[dict[str, str]] = field(default_factory=list)
    days: list[LearningDay] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "week_number": self.week_number,
            "week_title": self.week_title,
            "goal": self.goal,
            "difficulty": self.difficulty,
            "prerequisites": self.prerequisites,
            "dependency_weeks": self.dependency_weeks,
            "learning_objectives": self.learning_objectives,
            "resources": self.resources,
            "days": [
                day.to_dict() if isinstance(day, LearningDay) else day
                for day in self.days
            ],
        }


@dataclass
class Topic:
    """
    Core roadmap topic.

    The original topic-level interface is deliberately preserved because
    ProbabilityService and RoadmapOptimizer already operate on Topic objects.

    The new week_number, week_title, and days fields allow detailed curriculum
    information to be attached without breaking the existing optimizer.
    """

    topic_id: str
    title: str
    description: str
    difficulty: int
    estimated_hours: float

    prerequisites: list[str] = field(default_factory=list)
    learning_objectives: list[str] = field(default_factory=list)
    practice_questions: list[dict[str, Any]] = field(default_factory=list)
    resources: list[dict[str, str]] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    optional: bool = False

    # New detailed curriculum fields
    week_number: int = 1
    week_title: str = ""
    days: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resource_from_dict(data: dict[str, Any]) -> Resource:
    """
    Convert a dictionary into a Resource object.

    This helper is useful when curriculum data comes from Ollama JSON or
    SQLite rather than being constructed directly in Python.
    """

    return Resource(
        title=str(data.get("title", "")).strip(),
        type=str(data.get("type", "website")).strip(),
        url=str(data.get("url", "")).strip(),
        purpose=str(data.get("purpose", "")).strip(),
    )


def subtopic_from_dict(data: dict[str, Any]) -> Subtopic:
    """
    Convert dictionary curriculum data into a Subtopic object.
    """

    resources = [
        resource_from_dict(item)
        for item in data.get("resources", [])
        if isinstance(item, dict)
    ]

    return Subtopic(
        subtopic_id=str(data.get("subtopic_id", "")).strip(),
        title=str(data.get("title", "")).strip(),
        description=str(data.get("description", "")).strip(),
        estimated_hours=float(data.get("estimated_hours", 0)),
        learning_objectives=[
            str(item).strip()
            for item in data.get("learning_objectives", [])
            if str(item).strip()
        ],
        resources=resources,
        practice_tasks=[
            str(item).strip()
            for item in data.get("practice_tasks", [])
            if str(item).strip()
        ],
    )


def learning_day_from_dict(data: dict[str, Any]) -> LearningDay:
    """
    Convert dictionary curriculum data into a LearningDay object.
    """

    return LearningDay(
        day_number=int(data.get("day_number", 0)),
        title=str(data.get("title", "")).strip(),
        goal=str(data.get("goal", "")).strip(),
        subtopics=[
            subtopic_from_dict(item)
            for item in data.get("subtopics", [])
            if isinstance(item, dict)
        ],
        checkpoint=str(data.get("checkpoint", "")).strip(),
    )


def learning_week_from_dict(data: dict[str, Any]) -> LearningWeek:
    """
    Convert dictionary curriculum data into a LearningWeek object.
    """

    return LearningWeek(
        week_number=int(data.get("week_number", 0)),
        week_title=str(data.get("week_title", "")).strip(),
        goal=str(data.get("goal", "")).strip(),
        difficulty=int(data.get("difficulty", 1)),
        prerequisites=[
            str(item).strip()
            for item in data.get("prerequisites", [])
            if str(item).strip()
        ],
        dependency_weeks=[
            int(item)
            for item in data.get("dependency_weeks", [])
        ],
        learning_objectives=[
            str(item).strip()
            for item in data.get("learning_objectives", [])
            if str(item).strip()
        ],
        resources=[
            item
            for item in data.get("resources", [])
            if isinstance(item, dict)
        ],
        days=[
            learning_day_from_dict(item)
            for item in data.get("days", [])
            if isinstance(item, dict)
        ],
    )