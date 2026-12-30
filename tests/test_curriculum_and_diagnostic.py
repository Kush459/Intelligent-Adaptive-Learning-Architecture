import unittest
from iala.llm.ollama import OllamaRoadmapClient
from iala.llm.incremental import _clean_week_title, _outline_prompt
from iala.models import LearnerProfile
from iala.database import Database
from iala.probability_engine import ProbabilityService
from iala.services import IALAService
from app import create_app


class CurriculumAndDiagnosticTests(unittest.TestCase):
    def setUp(self):
        # Use a short timeout so tests execute rapidly without waiting on offline ports
        self.client = OllamaRoadmapClient("http://localhost:11434", "qwen2.5:3b", 0.1)

    def test_prerequisite_diagnostics_ten_questions_all_domains(self):
        domains = [
            "Machine Learning",
            "Java Spring Boot REST APIs",
            "Web Development with React and CSS",
            "Data Science with Pandas and SQL",
            "Python Programming Fundamentals",
            "Cybersecurity Foundations",
        ]
        for domain in domains:
            questions = self.client.generate_prerequisite_questions(domain, count=10)
            self.assertEqual(
                len(questions), 10,
                f"Domain '{domain}' did not generate exactly 10 questions (got {len(questions)})",
            )
            for q in questions:
                self.assertEqual(len(q["options"]), 4)
                self.assertIn(q["answer"], [0, 1, 2, 3])
                self.assertTrue(bool(q["question"]))
                self.assertTrue(bool(q["topic"]))

    def test_machine_learning_diagnostic_balance(self):
        questions = self.client.generate_prerequisite_questions("Machine Learning", count=10)
        self.assertEqual(len(questions), 10)

        topics = [q["topic"].lower() for q in questions]
        all_text = " ".join([q["question"].lower() for q in questions])

        # Verify key foundation subsets are represented
        self.assertTrue(any("python" in t for t in topics) or "python" in all_text)
        self.assertTrue(any("numpy" in t for t in topics) or "numpy" in all_text)
        self.assertTrue(any("pandas" in t for t in topics) or "pandas" in all_text)
        self.assertTrue(any("algebra" in t for t in topics) or "algebra" in all_text or "dot product" in all_text)
        self.assertTrue(any("probability" in t for t in topics) or "probability" in all_text or "coin" in all_text)
        self.assertTrue(any("statistics" in t for t in topics) or "statistics" in all_text or "variance" in all_text or "mean" in all_text)

    def test_flask_diagnostic_generate_endpoint_returns_ten_questions(self):
        app = create_app()
        with app.test_client() as c:
            with c.session_transaction() as sess:
                sess["user_id"] = 1

            response = c.post(
                "/api/diagnostic/generate",
                json={"subject": "Machine Learning", "duration_days": 30, "study_hours_per_day": 2},
            )
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertIn("questions", data)
            self.assertEqual(len(data["questions"]), 10)

    def test_clean_week_title_eliminates_generic_titles_and_prefixes(self):
        # 1. Strips "Week 1:" prefixes
        self.assertEqual(
            _clean_week_title("Week 1: Python Basics & Core Syntax", 1),
            "Python Basics & Core Syntax",
        )
        self.assertEqual(
            _clean_week_title("Week 2 - Data Wrangling with Pandas", 2),
            "Data Wrangling with Pandas",
        )

        # 2. Replaces generic "Foundations" with descriptive title from topics
        generic_raw = "Week 1: Foundations"
        topics = ["Python variables & data types", "Conditionals and loops", "Functions"]
        cleaned = _clean_week_title(generic_raw, 1, week_topics=topics, subject="Machine Learning")
        self.assertNotIn("foundations", cleaned.lower())
        self.assertIn("Python variables & data types", cleaned)

        # 3. Replaces generic "Core" or "Prerequisites"
        generic_core = "Core"
        cleaned_core = _clean_week_title(generic_core, 2, week_topics=["NumPy arrays", "Pandas DataFrames"])
        self.assertNotIn("core", cleaned_core.lower())
        self.assertTrue("NumPy arrays" in cleaned_core or "Pandas" in cleaned_core)

    def test_machine_learning_pedagogical_sequencing_in_curriculum(self):
        profile = LearnerProfile(
            subject="Machine Learning",
            current_level="beginner",
            target_level="intermediate",
            duration_days=30,
            study_hours_per_day=2.0,
            prior_knowledge=[],
        )
        topics, learner_analysis, prereq_map = self.client._fallback(profile, knowledge_state=None)
        self.assertTrue(len(topics) >= 4)

        # Week 1 MUST be Python
        week_1 = topics[0]
        self.assertEqual(week_1.week_number, 1)
        self.assertIn("Python", week_1.title)
        self.assertNotIn("Math", week_1.title)
        self.assertNotIn("Calculus", week_1.title)
        self.assertNotEqual(week_1.title.strip().lower(), "foundations")

        # Week 2 MUST be NumPy & Pandas
        week_2 = topics[1]
        self.assertEqual(week_2.week_number, 2)
        self.assertTrue("NumPy" in week_2.title or "Pandas" in week_2.title)

        # Later weeks advance to Stats and Machine Learning
        later_titles = [t.title for t in topics[2:]]
        self.assertTrue(any("Statistics" in t or "Probability" in t for t in later_titles))
        self.assertTrue(any("Machine Learning" in t for t in later_titles))

    def test_outline_prompt_enforces_machine_learning_blueprint(self):
        profile = LearnerProfile(
            subject="Machine Learning",
            current_level="beginner",
            target_level="intermediate",
            duration_days=35,
            study_hours_per_day=2.0,
            prior_knowledge=[],
        )
        prompt = _outline_prompt(profile, None, 5, client=self.client)

        # Assert mandatory sequencing rules are explicitly present
        self.assertIn("MANDATORY PEDAGOGICAL SEQUENCING (MACHINE LEARNING)", prompt)
        self.assertIn("Week 1 MUST be Python Programming", prompt)
        self.assertIn("NEVER begin with abstract math", prompt)
        self.assertIn("NumPy", prompt)
        self.assertIn("Pandas", prompt)
        self.assertIn("Supervised Machine Learning", prompt)
        self.assertIn("DO NOT use generic single-word titles like \"Foundations\"", prompt)

    def test_adaptation_notice_and_mastery_propagation(self):
        from iala.config import settings

        db = Database(
            host=settings.mysql_host,
            port=settings.mysql_port,
            user=settings.mysql_user,
            password=settings.mysql_password,
            database=settings.mysql_database,
        )
        db.initialize()
        created_roadmap_ids = []
        created_goal_ids = []

        try:
            prob = ProbabilityService({"low": 0.8, "moderate": 0.6, "high": 0.4})
            service = IALAService(db, self.client, prob)

            profile = LearnerProfile(
                subject="Machine Learning",
                current_level="beginner",
                target_level="intermediate",
                duration_days=30,
                study_hours_per_day=2.0,
                prior_knowledge=[],
            )

            # Create parent roadmap
            parent = service.create_roadmap(profile, user_id=1)
            parent_id = parent["roadmap_id"]
            created_roadmap_ids.append(parent_id)

            # Adapt roadmap with knowledge state (e.g. low mastery in NumPy, high in Python)
            knowledge_state = {
                "Python Programming": 0.90,
                "NumPy & Vectorized Math": 0.45,
                "Pandas DataFrames": 0.50,
            }
            adapted = service.create_roadmap(
                profile,
                user_id=1,
                parent_roadmap_id=parent_id,
                knowledge_state=knowledge_state,
            )
            created_roadmap_ids.append(adapted["roadmap_id"])

            # Verify adaptation notice exists and is descriptive
            self.assertIsNotNone(adapted.get("adaptation_notice"))
            notice = adapted["adaptation_notice"]
            self.assertIn("Allocated additional study hours", notice)
            self.assertTrue("NumPy" in notice or "Pandas" in notice)
            self.assertIn("Accelerated pacing", notice)
            self.assertIn("Python Programming", notice)

            # Verify adaptation notice is also embedded in the curriculum
            self.assertIn("adaptation_notice", adapted["curriculum"])
            self.assertEqual(adapted["curriculum"]["adaptation_notice"], notice)
        finally:
            if created_roadmap_ids:
                with db.connection() as conn:
                    with conn.cursor() as cur:
                        for rid in created_roadmap_ids:
                            cur.execute("SELECT goal_id FROM roadmaps WHERE id = %s", (rid,))
                            row = cur.fetchone()
                            if row:
                                created_goal_ids.append(row["goal_id"])
                            cur.execute("DELETE FROM todos WHERE roadmap_id = %s", (rid,))
                            cur.execute("DELETE FROM roadmaps WHERE id = %s", (rid,))
                        for gid in created_goal_ids:
                            cur.execute("DELETE FROM learning_goals WHERE id = %s", (gid,))


if __name__ == "__main__":
    unittest.main()
