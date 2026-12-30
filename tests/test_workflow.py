import unittest
import uuid
from unittest.mock import patch

from app import create_app
from iala.models import LearnerProfile


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.email = f"test-{uuid.uuid4().hex[:8]}@example.com"
        flask_app = create_app()
        self.service = flask_app.extensions["iala_service"]
        self.app = flask_app.test_client()
        registration = self.app.post(
            "/",
            data={"name": "Test Learner", "email": self.email, "password": "secure-pass"},
            follow_redirects=False,
        )
        self.assertEqual(registration.status_code, 302)

    def tearDown(self):
        with self.service.db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM users WHERE email = %s", (self.email,))
                user = cur.fetchone()
                if user:
                    uid = user["id"]
                    cur.execute("SELECT id, goal_id FROM roadmaps WHERE user_id = %s", (uid,))
                    roadmaps = cur.fetchall()
                    for r in roadmaps:
                        cur.execute("DELETE FROM quiz_attempts WHERE roadmap_id = %s", (r["id"],))
                        cur.execute("DELETE FROM topic_mastery WHERE roadmap_id = %s", (r["id"],))
                        cur.execute("DELETE FROM adaptations WHERE roadmap_id = %s", (r["id"],))
                        cur.execute("DELETE FROM module_attempts WHERE roadmap_id = %s", (r["id"],))
                        cur.execute("DELETE FROM todos WHERE roadmap_id = %s", (r["id"],))
                        cur.execute("DELETE FROM roadmaps WHERE id = %s", (r["id"],))
                        cur.execute("DELETE FROM learning_goals WHERE id = %s", (r["goal_id"],))
                    cur.execute("DELETE FROM users WHERE id = %s", (uid,))

    def test_zero_hours_and_adaptive_quiz_workflow(self):
        def fake_generate(client, profile, knowledge_state=None, progress_callback=None):
            topics, learner_analysis, prereq_map = client._fallback(profile, knowledge_state)
            return topics, "test fallback", learner_analysis, prereq_map

        with patch("iala.services.generate_incremental", side_effect=fake_generate):
            response = self.app.post(
                "/api/roadmaps",
                json={
                    "subject": "Machine Learning",
                    "current_level": "beginner",
                    "target_level": "intermediate",
                    "study_hours_per_day": 0,
                    "duration_days": 30,
                },
            )
        self.assertEqual(response.status_code, 201)
        roadmap = response.get_json()
        first_topic = roadmap["original_roadmap"][0]
        first_subtopic = first_topic["days"][0]["subtopics"][0]
        self.assertGreaterEqual(len(first_subtopic["resources"]), 3)
        self.assertTrue(roadmap["optimized"]["capacity_warning"])

        quiz = self.app.post(
            f"/api/roadmaps/{roadmap['roadmap_id']}/quiz",
            json={"topic_id": first_topic["topic_id"], "score": 10, "total": 10},
        )
        self.assertEqual(quiz.status_code, 200)
        self.assertGreater(quiz.get_json()["posterior_mastery"], 0.5)

    def test_empty_and_duplicate_llm_structures_are_rejected(self):
        client = self.service.llm
        profile = LearnerProfile(
            subject="Machine Learning",
            current_level="beginner",
            target_level="intermediate",
            study_hours_per_day=2.0,
            duration_days=2,
        )
        with self.assertRaises(ValueError):
            client._validate_curriculum({"weeks": []}, profile, None)

        day_one = {
            "day_number": 1,
            "title": "Day 1",
            "goal": "Intro",
            "subtopics": [
                {
                    "title": "Python Variables",
                    "description": "Learn variables",
                    "estimated_hours": 1.0,
                    "learning_objectives": ["Use variables"],
                    "resources": [],
                    "practice_tasks": ["Create variables"],
                }
            ],
            "checkpoint": "Done",
        }
        with self.assertRaises(ValueError):
            client._validate_curriculum(
                {"weeks": [{"week_number": 1, "week_title": "Week 1", "days": [day_one, day_one]}]},
                profile,
                None,
            )
