import unittest
import uuid
from app import create_app


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.email = f"test-{uuid.uuid4().hex[:8]}@example.com"
        flask_app = create_app()
        self.service = flask_app.extensions["iala_service"]
        llm = self.service.llm
        llm.generate = lambda profile: (llm._fallback(profile), "test fallback")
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
        response = self.app.post("/api/roadmaps", json={"subject":"Machine Learning","current_level":"beginner","target_level":"intermediate","study_hours_per_day":0,"duration_days":30})
        self.assertEqual(response.status_code, 201); roadmap = response.get_json()
        self.assertEqual(len(roadmap["original_roadmap"][0]["resources"]), 3)
        self.assertTrue(roadmap["optimized"]["capacity_warning"])
        quiz = self.app.post(f"/api/roadmaps/{roadmap['roadmap_id']}/quiz", json={"topic_id":"topic_01","score":10,"total":10})
        self.assertEqual(quiz.status_code, 200); self.assertGreater(quiz.get_json()["posterior_mastery"], .5)

    def test_empty_and_duplicate_llm_structures_are_rejected(self):
        client = create_app().extensions["iala_service"].llm
        with self.assertRaises(ValueError): client._validate({"topics": []})
        topic = {"title":"A","description":"x","difficulty":1,"estimated_hours":1}
        with self.assertRaises(ValueError): client._validate({"topics":[topic, topic]})
