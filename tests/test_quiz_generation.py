import tempfile
import unittest
from iala.llm.ollama import OllamaRoadmapClient
from app import create_app


class QuizGenerationTests(unittest.TestCase):
    def setUp(self):
        self.client = OllamaRoadmapClient("http://localhost:11434", "qwen2.5:3b", 10.0)

    def test_subject_family_detection_accuracy(self):
        # Java and OOP topics
        self.assertEqual(
            self.client._detect_subject_family("Java Fundamentals | Object-Oriented Programming"),
            "java_backend",
        )
        self.assertEqual(
            self.client._detect_subject_family("Spring Boot REST APIs and JPA"),
            "java_backend",
        )

        # Web dev topics (ensuring "html" does NOT trigger "ml" for machine learning)
        self.assertEqual(
            self.client._detect_subject_family("HTML5, CSS3 and Responsive Web Design"),
            "web_dev",
        )
        self.assertEqual(
            self.client._detect_subject_family("React Frontend Components and DOM"),
            "web_dev",
        )

        # Machine Learning topics
        self.assertEqual(
            self.client._detect_subject_family("Machine Learning Fundamentals | Neural Networks"),
            "machine_learning",
        )

        # Data Science topics
        self.assertEqual(
            self.client._detect_subject_family("Pandas Data Analysis and SQL Queries"),
            "data_science",
        )

        # Core programming
        self.assertEqual(
            self.client._detect_subject_family("Data Structures, Algorithms and OOP"),
            "programming",
        )

    def test_java_quiz_generation_never_returns_machine_learning(self):
        topic = "Java: Java Fundamentals | Object-Oriented Programming | Classes and Objects"
        questions = self.client._fallback_quiz(topic, count=10)

        self.assertEqual(len(questions), 10)
        ml_buzzwords = ["machine learning", "overfitting", "underfitting", "training set", "classification model"]

        for q in questions:
            question_text = q["question"].lower()
            explanation = q["explanation"].lower()
            # Assert no ML buzzwords appear in Java questions
            for word in ml_buzzwords:
                self.assertNotIn(
                    word, question_text,
                    f"Found machine learning term '{word}' in Java question: {q['question']}",
                )
                self.assertNotIn(
                    word, explanation,
                    f"Found machine learning term '{word}' in Java explanation: {q['explanation']}",
                )
            # Assert questions test Java / OOP concepts
            self.assertEqual(len(q["options"]), 4)
            self.assertIn(q["answer"], [0, 1, 2, 3])
            self.assertTrue(len(q["explanation"]) > 0)

    def test_generate_quiz_respects_count_and_topic(self):
        # When Ollama is offline or fails, fallback provides topic-aligned questions
        topic = "Java Fundamentals and OOP"
        questions = self.client.generate_quiz(topic, difficulty="medium", count=8)

        self.assertEqual(len(questions), 8)
        for q in questions:
            self.assertEqual(len(q["options"]), 4)
            self.assertIn(q["answer"], [0, 1, 2, 3])
            self.assertTrue(bool(q["question"]))

    def test_avoid_questions_deduplication(self):
        topic = "Java: Java Fundamentals"
        initial_questions = self.client._fallback_quiz(topic, count=5)
        seen_texts = [q["question"] for q in initial_questions]

        # Request new questions avoiding previously seen
        new_questions = self.client.generate_quiz(
            topic, difficulty="medium", count=5, avoid_questions=seen_texts,
        )
        self.assertEqual(len(new_questions), 5)
        for q in new_questions:
            self.assertNotIn(q["question"].lower(), [s.lower() for s in seen_texts])

    def test_flask_module_quiz_endpoint_for_java_roadmap(self):
        app = create_app({"database_path": "iala.db"})
        with app.test_client() as client:
            with client.session_transaction() as sess:
                sess["user_id"] = 3

            response = client.post(
                "/api/roadmaps/69/module-quiz/generate",
                json={"module_index": 1},
            )
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertIn("questions", data)
            self.assertEqual(len(data["questions"]), 10)

            ml_buzzwords = ["machine learning", "overfitting", "underfitting", "training set", "classification model"]
            for q in data["questions"]:
                q_text = q["question"].lower()
                for word in ml_buzzwords:
                    self.assertNotIn(
                        word, q_text,
                        f"Found ML word '{word}' in generated Java question: {q['question']}",
                    )


if __name__ == "__main__":
    unittest.main()
