import os
import tempfile
import unittest
from app import create_app
from iala.models import LearnerProfile, Topic


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.db_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False); self.db_file.close()
        flask_app = create_app({"database_path": self.db_file.name})
        llm = flask_app.extensions["iala_service"].llm
        llm.generate = lambda profile: (llm._fallback(profile), "test fallback")
        self.app = flask_app.test_client()
        registration = self.app.post("/", data={"name": "Test Learner", "email": "test@example.com", "password": "secure-pass"}, follow_redirects=False)
        self.assertEqual(registration.status_code, 302)

    def tearDown(self): os.unlink(self.db_file.name)

    def test_zero_hours_and_adaptive_quiz_workflow(self):
        response = self.app.post("/api/roadmaps", json={"subject":"Machine Learning","current_level":"beginner","target_level":"intermediate","study_hours_per_day":0,"duration_days":30})
        self.assertEqual(response.status_code, 201); roadmap = response.get_json()
        self.assertEqual(len(roadmap["original_roadmap"][0]["resources"]), 3)
        self.assertTrue(roadmap["optimized"]["capacity_warning"])
        quiz = self.app.post(f"/api/roadmaps/{roadmap['roadmap_id']}/quiz", json={"topic_id":"topic_01","score":10,"total":10})
        self.assertEqual(quiz.status_code, 200); self.assertGreater(quiz.get_json()["posterior_mastery"], .5)

    def test_empty_and_duplicate_llm_structures_are_rejected(self):
        client = create_app({"database_path": self.db_file.name}).extensions["iala_service"].llm
        with self.assertRaises(ValueError): client._validate({"topics": []})
        topic = {"title":"A","description":"x","difficulty":1,"estimated_hours":1}
        with self.assertRaises(ValueError): client._validate({"topics":[topic, topic]})
