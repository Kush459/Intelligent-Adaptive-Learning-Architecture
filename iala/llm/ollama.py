import json
import logging
import re
from urllib.parse import quote_plus
from typing import Any

import requests

from iala.models import LearnerProfile, Topic

logger = logging.getLogger(__name__)


class OllamaRoadmapClient:
    """
    Ollama client responsible only for generating learning content.

    Architectural rule:
    - Ollama generates curriculum/content.
    - ProbabilityService performs all probability calculations.
    - RoadmapOptimizer performs scheduling, risk and adaptation decisions.
    """

    def __init__(self, base_url: str, model: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def check_connection(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return response.ok
        except requests.RequestException:
            return False

    # ------------------------------------------------------------------
    # Main roadmap generation
    # ------------------------------------------------------------------

    def generate(
        self,
        profile: LearnerProfile,
        knowledge_state: dict[str, float] | None = None,
    ) -> tuple[list[Topic], str, dict[str, Any], dict[str, Any]]:

        prompt = self._prompt(profile, knowledge_state)

        for _ in range(2):
            try:
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "format": "json",
                    },
                    timeout=self.timeout,
                )
                response.raise_for_status()

                raw_response = response.json().get("response", "")
                payload = json.loads(self._extract_json(raw_response))

                topics, learner_analysis, prerequisite_map = self._validate_curriculum(
                    payload, profile, knowledge_state,
                )
                return topics, "ollama", learner_analysis, prerequisite_map

            except (
                requests.RequestException,
                KeyError,
                TypeError,
                ValueError,
                json.JSONDecodeError,
            ):
                continue

        fallback_topics, learner_analysis, prereq_map = self._fallback(
            profile, knowledge_state,
        )
        return (
            fallback_topics,
            "Deterministic fallback roadmap",
            learner_analysis,
            prereq_map,
        )

    # ------------------------------------------------------------------
    # Diagnostic
    # ------------------------------------------------------------------

    def diagnostic(self, subject: str, prior_knowledge: list[str]) -> list[dict]:
        return [
            {
                "id": f"prior_{index}",
                "question": (
                    f"How confidently can you explain and apply "
                    f"{skill} for {subject}?"
                ),
                "options": [
                    "Not yet",
                    "With guidance",
                    "Independently",
                    "I could teach it",
                ],
                "self_assessment": True,
            }
            for index, skill in enumerate(prior_knowledge[:5], 1)
        ]

    # ------------------------------------------------------------------
    # Prerequisite questions
    # ------------------------------------------------------------------

    def generate_prerequisite_questions(self, subject: str, count: int = 10) -> list[dict]:

        family = self._detect_subject_family(subject)
        hint = self._family_hint(family)

        if self.check_connection():

            prompt = f"""
Return ONLY valid JSON.

You are building a short prerequisite diagnostic for a learner who wants
to study: {subject}

Generate exactly {count} multiple-choice questions that test ONLY the
prerequisites and foundations required to study this subject — NOT the
subject itself.

{hint}

Hard rules:
- One concept per question. Short, direct wording.
- No "all of the above", no "none of the above".
- Every question MUST have a UNIQUE wording.
- Exactly four options per question. Exactly one correct answer (0-3).
- Include a short "topic" label naming the prerequisite concept.
- Do NOT test the target subject.
- Do NOT include markdown.

Required format:

{{
  "questions": [
    {{
      "id": "q1",
      "topic": "…",
      "question": "…",
      "options": ["…", "…", "…", "…"],
      "answer": 0
    }}
  ]
}}
"""

            cleaned = self._try_diagnostic_prompt(prompt, count)
            if cleaned is not None:
                return cleaned

        return self._offline_diagnostic(subject, family, count)

    def _try_diagnostic_prompt(self, prompt: str, count: int):
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                },
                timeout=self.timeout,
            )
            response.raise_for_status()

            raw = json.loads(self._extract_json(response.json()["response"]))
            questions = raw.get("questions", [])

            cleaned = []
            seen = set()

            for index, q in enumerate(questions[: count * 2], 1):
                if not isinstance(q, dict):
                    continue
                opts = q.get("options", [])
                if not isinstance(opts, list) or len(opts) != 4:
                    continue
                try:
                    answer = int(q.get("answer", -1))
                except (TypeError, ValueError):
                    continue
                if not 0 <= answer <= 3:
                    continue
                text = str(q.get("question", "")).strip()
                if not text or text.lower() in seen:
                    continue
                seen.add(text.lower())
                cleaned.append({
                    "id": str(q.get("id") or f"q{index}"),
                    "topic": str(q.get("topic", "Foundations")),
                    "question": text,
                    "options": [str(o) for o in opts],
                    "answer": answer,
                })
                if len(cleaned) >= count:
                    break

            return cleaned if len(cleaned) == count else None

        except (
            requests.RequestException,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ):
            return None

    # ------------------------------------------------------------------
    # Offline diagnostic generators
    # ------------------------------------------------------------------

    def _offline_diagnostic(self, subject, family, count):
        generators = {
            "machine_learning": self._ml_prerequisite_questions,
            "java_backend": self._java_prerequisite_questions,
            "web_dev": self._web_prerequisite_questions,
            "data_science": self._ds_prerequisite_questions,
            "programming": self._prog_prerequisite_questions,
            "general": self._general_prerequisite_questions,
        }
        gen = generators.get(family, self._general_prerequisite_questions)
        questions = gen(subject)
        seen = set()
        unique = []
        for q in questions:
            key = q["question"].lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(q)
            if len(unique) >= count:
                break
        return unique

    def _ml_prerequisite_questions(self, subject):
        return [
            {"id": "q1", "topic": "Python", "question": "What does this Python code print?  print(len([1, 2, 3]))", "options": ["3", "[1, 2, 3]", "1", "error"], "answer": 0},
            {"id": "q2", "topic": "Python", "question": "Which keyword defines a function in Python?", "options": ["func", "def", "function", "lambda"], "answer": 1},
            {"id": "q3", "topic": "Python", "question": "If nums = [10, 20, 30, 40], what does nums[1:3] return in Python?", "options": ["[10, 20]", "[20, 30]", "[20, 30, 40]", "[10, 20, 30]"], "answer": 1},
            {"id": "q4", "topic": "NumPy", "question": "What does np.shape([1, 2, 3]) return?", "options": ["(3,)", "[1, 2, 3]", "3", "None"], "answer": 0},
            {"id": "q5", "topic": "Pandas", "question": "In pandas, what is a DataFrame?", "options": ["A 1D array", "A 2D tabular structure", "A plot type", "A sorting algorithm"], "answer": 1},
            {"id": "q6", "topic": "Algebra", "question": "If y = 3x + 2 and x = 4, what is y?", "options": ["10", "12", "14", "16"], "answer": 2},
            {"id": "q7", "topic": "Linear Algebra", "question": "What is the dot product of vectors [1, 2] and [3, 4]?", "options": ["7", "10", "11", "14"], "answer": 2},
            {"id": "q8", "topic": "Probability", "question": "When you flip a fair coin twice, what is the probability of two heads?", "options": ["1/2", "1/3", "1/4", "1/8"], "answer": 2},
            {"id": "q9", "topic": "Statistics", "question": "Which statistic best describes the spread or dispersion of data?", "options": ["Mean", "Median", "Variance", "Mode"], "answer": 2},
            {"id": "q10", "topic": "Statistics", "question": "Which measure of central tendency is most sensitive to extreme outliers?", "options": ["Mean", "Median", "Mode", "Interquartile range"], "answer": 0},
        ]

    def _java_prerequisite_questions(self, subject):
        return [
            {"id": "q1", "topic": "Java", "question": "Which Java keyword is used to define a subclass?", "options": ["implements", "extends", "inherits", "derives"], "answer": 1},
            {"id": "q2", "topic": "OOP", "question": "In Java, what does the 'private' access modifier mean?", "options": ["Visible to all classes", "Visible only within the same package", "Visible only within the same class", "Visible only to subclasses"], "answer": 2},
            {"id": "q3", "topic": "Java Collections", "question": "Which Java interface stores unique elements without duplicates?", "options": ["List", "Set", "Map", "Queue"], "answer": 1},
            {"id": "q4", "topic": "OOP", "question": "In OOP, wrapping data and methods into a single class while restricting direct access is called:", "options": ["Encapsulation", "Inheritance", "Polymorphism", "Abstraction"], "answer": 0},
            {"id": "q5", "topic": "HTTP", "question": "Which HTTP method is idempotent and typically used to fetch a resource?", "options": ["POST", "GET", "PATCH", "DELETE"], "answer": 1},
            {"id": "q6", "topic": "HTTP", "question": "What does HTTP status code 404 mean?", "options": ["Server error", "Not found", "Unauthorized", "Redirect"], "answer": 1},
            {"id": "q7", "topic": "REST", "question": "In REST, a resource is best identified by:", "options": ["An HTTP header", "A URL path", "A JSON body key", "A cookie"], "answer": 1},
            {"id": "q8", "topic": "Maven", "question": "What file declares dependencies in a Maven project?", "options": ["build.gradle", "pom.xml", "package.json", "requirements.txt"], "answer": 1},
            {"id": "q9", "topic": "Spring", "question": "What does the @Autowired annotation do in Spring?", "options": ["Declares a REST endpoint", "Injects a dependency", "Compiles the project", "Encrypts a field"], "answer": 1},
            {"id": "q10", "topic": "SQL", "question": "Which SQL clause filters rows based on a condition?", "options": ["ORDER BY", "GROUP BY", "WHERE", "HAVING"], "answer": 2},
        ]

    def _web_prerequisite_questions(self, subject):
        return [
            {"id": "q1", "topic": "HTML", "question": "Which HTML tag creates a hyperlink?", "options": ["<link>", "<a>", "<href>", "<url>"], "answer": 1},
            {"id": "q2", "topic": "CSS", "question": "Which CSS property changes text color?", "options": ["font-color", "text-color", "color", "foreground"], "answer": 2},
            {"id": "q3", "topic": "CSS", "question": "Which CSS display value makes an element a flex container?", "options": ["block", "flex", "grid", "inline-flex"], "answer": 1},
            {"id": "q4", "topic": "CSS", "question": "In the standard CSS box model, which layer immediately surrounds the padding?", "options": ["Content", "Border", "Margin", "Outline"], "answer": 1},
            {"id": "q5", "topic": "JavaScript", "question": "Which JavaScript method selects the first matching DOM element?", "options": ["document.getElementById", "document.querySelector", "document.getElement", "document.find"], "answer": 1},
            {"id": "q6", "topic": "JavaScript", "question": "Which keyword declares a block-scoped variable in modern JS?", "options": ["var", "let", "def", "dim"], "answer": 1},
            {"id": "q7", "topic": "JavaScript", "question": "What does Array.prototype.map() return in JavaScript?", "options": ["The original array mutated", "A new array of transformed elements", "A boolean value", "The array length"], "answer": 1},
            {"id": "q8", "topic": "HTTP", "question": "Which HTTP status code means 'Not Found'?", "options": ["200", "301", "404", "500"], "answer": 2},
            {"id": "q9", "topic": "npm", "question": "What file records a Node project's dependencies?", "options": ["pom.xml", "package.json", "requirements.txt", "Gemfile"], "answer": 1},
            {"id": "q10", "topic": "HTTP", "question": "Which HTTP method is best for creating a new resource on a server?", "options": ["GET", "POST", "HEAD", "OPTIONS"], "answer": 1},
        ]

    def _ds_prerequisite_questions(self, subject):
        return [
            {"id": "q1", "topic": "Python", "question": "Which pandas method loads a CSV file into a DataFrame?", "options": ["pd.load_csv", "pd.read_csv", "pd.open_csv", "pd.csv"], "answer": 1},
            {"id": "q2", "topic": "pandas", "question": "In pandas, what does df.groupby('x').mean() return?", "options": ["A single number", "A DataFrame of group means", "A list of groups", "An error"], "answer": 1},
            {"id": "q3", "topic": "pandas", "question": "Which method drops rows with missing (NaN) values in a DataFrame?", "options": ["df.drop_na()", "df.dropna()", "df.remove_null()", "df.clean()"], "answer": 1},
            {"id": "q4", "topic": "SQL", "question": "Which SQL keyword retrieves unique rows?", "options": ["UNIQUE", "DISTINCT", "FILTER", "SEPARATE"], "answer": 1},
            {"id": "q5", "topic": "SQL", "question": "Which SQL JOIN returns only matching rows from both tables?", "options": ["LEFT JOIN", "INNER JOIN", "FULL JOIN", "CROSS JOIN"], "answer": 1},
            {"id": "q6", "topic": "SQL", "question": "Which SQL function returns the total count of rows?", "options": ["SUM()", "COUNT()", "TOTAL()", "ROWS()"], "answer": 1},
            {"id": "q7", "topic": "Statistics", "question": "Which measure describes the middle value of a sorted list?", "options": ["Mean", "Median", "Variance", "Mode"], "answer": 1},
            {"id": "q8", "topic": "Statistics", "question": "What does a correlation of +0.9 between X and Y suggest?", "options": ["X causes Y", "Strong positive linear association", "No relationship", "Perfect nonlinear fit"], "answer": 1},
            {"id": "q9", "topic": "Excel", "question": "In Excel, which function looks up a value by exact match?", "options": ["SUM", "VLOOKUP", "COUNTIF", "IFERROR"], "answer": 1},
            {"id": "q10", "topic": "Python", "question": "What is a Python list comprehension?", "options": ["A short syntax for creating lists", "A function to sort lists", "A type of loop", "A dictionary method"], "answer": 0},
        ]

    def _prog_prerequisite_questions(self, subject):
        return [
            {"id": "q1", "topic": "Programming", "question": "What does a function return if it has no explicit return statement in Python?", "options": ["0", "None", "An empty string", "An error"], "answer": 1},
            {"id": "q2", "topic": "Programming", "question": "In most languages, what is a variable?", "options": ["A named container for a value", "A fixed constant", "A type of function", "A compiler directive"], "answer": 0},
            {"id": "q3", "topic": "Programming", "question": "Which loop runs while a condition is true?", "options": ["for", "while", "repeat", "match"], "answer": 1},
            {"id": "q4", "topic": "OOP", "question": "In OOP, what is inheritance?", "options": ["Copying code from one file to another", "A class deriving properties from another class", "Encrypting object fields", "Sorting object attributes"], "answer": 1},
            {"id": "q5", "topic": "Git", "question": "Which git command creates a local copy of a remote repository?", "options": ["git init", "git clone", "git fetch", "git pull"], "answer": 1},
            {"id": "q6", "topic": "Git", "question": "What does 'git commit' do?", "options": ["Sends changes to a remote", "Records staged changes in local history", "Discards changes", "Creates a new branch"], "answer": 1},
            {"id": "q7", "topic": "Programming", "question": "What does a compiler do?", "options": ["Runs the program", "Translates source code into machine code or bytecode", "Formats code", "Debugs runtime errors"], "answer": 1},
            {"id": "q8", "topic": "Programming", "question": "What is a conditional statement?", "options": ["A statement that repeats a block", "A statement that executes a block only if a condition holds", "A function that always returns True", "A type of variable"], "answer": 1},
            {"id": "q9", "topic": "Data Structures", "question": "Which data structure follows First-In, First-Out (FIFO) ordering?", "options": ["Stack", "Queue", "Binary Tree", "Hash Map"], "answer": 1},
            {"id": "q10", "topic": "Algorithms", "question": "What is the average time complexity of looking up a key in a hash table?", "options": ["O(1)", "O(n)", "O(log n)", "O(n^2)"], "answer": 0},
        ]

    def _general_prerequisite_questions(self, subject):
        safe_subject = subject or "this subject"
        return [
            {"id": "q1", "topic": "Exposure", "question": f"Have you studied {safe_subject} at any level before?", "options": ["Never", "Read a little but no practice", "Practiced informally", "Structured study"], "answer": 0},
            {"id": "q2", "topic": "Tools", "question": f"Do you have the basic tools or setup needed to practice {safe_subject}?", "options": ["No idea what's needed", "Know what's needed but don't have it", "Have most of it", "Fully set up"], "answer": 0},
            {"id": "q3", "topic": "Foundations", "question": f"How comfortable are you with the maths or theory that {safe_subject} assumes?", "options": ["Not at all", "Some exposure", "Comfortable", "Very comfortable"], "answer": 0},
            {"id": "q4", "topic": "Time", "question": f"How much time can you dedicate weekly to {safe_subject}?", "options": ["Less than 2 hours", "2–5 hours", "5–10 hours", "More than 10 hours"], "answer": 0},
            {"id": "q5", "topic": "Goal", "question": f"What is your main reason for learning {safe_subject}?", "options": ["Curiosity", "Job or career change", "Academic requirement", "Personal project"], "answer": 0},
            {"id": "q6", "topic": "Learning style", "question": "Which learning format works best for you?", "options": ["Reading documentation or books", "Watching videos", "Doing hands-on projects", "Live classes or tutoring"], "answer": 0},
            {"id": "q7", "topic": "Related knowledge", "question": f"Is there any closely related field you already know that helps with {safe_subject}?", "options": ["None", "A little overlap", "Meaningful overlap", "Strongly related"], "answer": 0},
            {"id": "q8", "topic": "Practice", "question": "How often do you prefer to practice after learning something new?", "options": ["Immediately, same day", "Within a few days", "Only when stuck", "Rarely"], "answer": 0},
            {"id": "q9", "topic": "Project Goal", "question": f"Do you plan to build a capstone project for {safe_subject}?", "options": ["Yes actively", "Maybe", "Just for conceptual knowledge", "Not sure"], "answer": 0},
            {"id": "q10", "topic": "Self-direction", "question": "How do you handle encountering unfamiliar bugs or errors while learning?", "options": ["Search official docs & debug", "Ask in communities", "Follow step-by-step guides", "Give up or pause"], "answer": 0},
        ]

    # ==================================================================
    # QUIZ GENERATION — difficulty-aware + repetition-aware
    # ==================================================================

    def generate_quiz(
        self,
        topic: str,
        difficulty: str,
        count: int,
        avoid_questions: list[str] | None = None,
    ) -> list[dict]:
        """
        Generate answer-keyed MCQs.

        Parameters:
            topic             — subject/topic string
            difficulty        — "easy" | "medium" | "hard"
            count             — number of questions
            avoid_questions   — list of previously-seen question strings
                                (used to prevent repeats across retries)

        If Ollama is unavailable or returns fewer questions than requested,
        uses the deterministic, topic-aware question bank to complete the set.
        """

        difficulty = (difficulty or "medium").lower()
        if difficulty not in {"easy", "medium", "hard"}:
            difficulty = "medium"

        collected_questions: list[dict] = []
        seen_texts: set[str] = set()
        if avoid_questions:
            seen_texts.update(str(q).strip().lower() for q in avoid_questions if str(q).strip())

        if self.check_connection():

            avoid_block = ""
            if avoid_questions:
                # Cap at 25 to keep prompt size reasonable
                sample = avoid_questions[-25:]
                bullet = "\n".join(f"- {str(q)[:140]}" for q in sample if str(q).strip())
                if bullet:
                    avoid_block = (
                        "\n\nDO NOT REPEAT OR PARAPHRASE ANY OF THE FOLLOWING "
                        "QUESTIONS ALREADY SHOWN TO THE LEARNER. Create entirely "
                        "new questions covering different angles or subtopics:\n"
                        f"{bullet}\n"
                    )

            style_rules = self._difficulty_style_rules(difficulty)

            prompt = f"""
Return ONLY valid JSON.

You are an expert examiner creating a multiple-choice test.

TOPIC
-----
{topic}

DIFFICULTY
----------
{difficulty}

NUMBER OF QUESTIONS
-------------------
{count}

{style_rules}
{avoid_block}

OUTPUT FORMAT (STRICT)
----------------------
Return ONLY this JSON object. No markdown, no commentary, no code fences.

{{
  "questions": [
    {{
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "answer": 0,
      "explanation": "..."
    }}
  ]
}}

RULES
-----
- Exactly four options per question.
- Exactly one correct answer, integer index 0–3.
- Every question must be UNIQUE and strictly test the TOPIC above.
- Every wrong option must be a plausible distractor (not obviously wrong).
- No "all of the above", "none of the above".
- Include a short explanation for the correct answer.
- Do NOT calculate probabilities or Bayesian values.
- Do NOT include markdown.
"""

            for attempt in range(2):
                try:
                    response = requests.post(
                        f"{self.base_url}/api/generate",
                        json={
                            "model": self.model,
                            "prompt": prompt,
                            "stream": False,
                            "format": "json",
                            "options": {
                                "temperature": 0.85,
                                "top_p": 0.95,
                            },
                        },
                        timeout=self.timeout,
                    )
                    response.raise_for_status()

                    raw_resp = response.json().get("response", "")
                    raw_json = json.loads(self._extract_json(raw_resp))
                    raw_qs = raw_json.get("questions", [])

                    valid_qs = self._extract_valid_questions(raw_qs, seen_texts)
                    for q in valid_qs:
                        collected_questions.append(q)
                        seen_texts.add(q["question"].strip().lower())

                    if len(collected_questions) >= count:
                        return collected_questions[:count]

                except Exception as exc:
                    logger.warning("Ollama quiz generation attempt %d failed: %s", attempt + 1, exc)

        # If Ollama is unavailable or returned fewer questions than required:
        # Top up with topic-appropriate questions from the matching subject bank
        needed = count - len(collected_questions)
        fallback_qs = self._fallback_quiz(topic, max(count, needed * 2))
        for fq in fallback_qs:
            q_text = fq["question"].strip().lower()
            if q_text not in seen_texts:
                collected_questions.append(fq)
                seen_texts.add(q_text)
                if len(collected_questions) >= count:
                    break

        return collected_questions[:count]

    # ------------------------------------------------------------------
    # Difficulty-specific prompt block
    # ------------------------------------------------------------------

    @staticmethod
    def _difficulty_style_rules(difficulty: str) -> str:
        if difficulty == "easy":
            return (
                "STYLE (EASY)\n"
                "-----------\n"
                "- Test direct recall of the core facts, keywords, and foundational definitions of the TOPIC.\n"
                "- One-step questions.\n"
                "- Clear, unambiguous distractors.\n"
                "- Strictly adhere to the TOPIC provided."
            )

        if difficulty == "hard":
            return (
                "STYLE (HARD)\n"
                "-----------\n"
                "Every question MUST require the learner to reason, apply, or "
                "combine knowledge — not just recall a definition.\n\n"
                "Requirements for EVERY hard question:\n"
                "1. Present a realistic SCENARIO, code snippet, or trade-off strictly about the TOPIC above.\n"
                "2. Require MULTI-STEP reasoning — at least two concepts within the topic must be "
                "combined to reach the answer.\n"
                "3. Wrong options must be PLAUSIBLE — they must correspond to "
                "common misconceptions or near-miss reasoning.\n"
                "4. Test edge cases, trade-offs, or 'why does this fail' rather "
                "than simple look-up.\n"
                "5. Stay strictly focused on the TOPIC provided above."
            )

        # medium (default)
        return (
            "STYLE (MEDIUM)\n"
            "-------------\n"
            "- Test understanding and application, not just definitions.\n"
            "- Require 1–2 steps of reasoning.\n"
            "- Include distractors that reflect partial understanding.\n"
            "- Prefer 'which of these is correct / why' over 'what is the "
            "name of X'.\n"
            "- Stay strictly focused on the TOPIC provided above."
        )

    # ------------------------------------------------------------------
    # Validate LLM-generated quiz output
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_valid_questions(questions, seen_texts=None):
        if not isinstance(questions, list):
            return []
        out = []
        seen = set(seen_texts or [])
        for q in questions:
            if not isinstance(q, dict):
                continue
            opts = q.get("options", [])
            if not isinstance(opts, list) or len(opts) != 4:
                continue
            try:
                ans = int(q.get("answer", -1))
            except (TypeError, ValueError):
                continue
            if not 0 <= ans <= 3:
                continue
            text = str(q.get("question", "")).strip()
            if not text or text.lower() in seen:
                continue
            seen.add(text.lower())
            out.append({
                "question": text,
                "options": [str(o) for o in opts],
                "answer": ans,
                "explanation": str(q.get("explanation", "")).strip(),
            })
        return out

    @classmethod
    def _validate_quiz_questions(cls, questions, expected_count):
        valid = cls._extract_valid_questions(questions)
        return valid[:expected_count] if len(valid) >= expected_count else None

    # ------------------------------------------------------------------
    # Curriculum prompt
    # ------------------------------------------------------------------

    @staticmethod
    def _prompt(profile, knowledge_state=None):
        prior_list = (
            ", ".join(profile.prior_knowledge)
            if profile.prior_knowledge else "none stated"
        )
        total_hours = profile.study_hours_per_day * profile.duration_days

        if knowledge_state:
            lines = "\n".join(
                f"- {skill}: {round(score * 100)}% mastery"
                for skill, score in sorted(knowledge_state.items(), key=lambda kv: kv[1])
            )
            kb = (
                "DIAGNOSTIC MASTERY (measured, authoritative):\n" + lines
            )
        else:
            kb = (
                "DIAGNOSTIC MASTERY: not measured. Rely on stated prior "
                "knowledge; assume Unknown for anything not stated."
            )

        return f"""
You are an expert adaptive curriculum designer.

TASK
----
Design a personalized, prerequisite-aware learning roadmap for:

    Target subject: {profile.subject}
    Current level:  {profile.current_level}
    Target level:   {profile.target_level}
    Duration:       {profile.duration_days} days
    Daily time:     {profile.study_hours_per_day} hours/day
    Total budget:   {total_hours} hours
    Stated prior:   {prior_list}

{kb}

CRITICAL PRINCIPLE
------------------
NEVER begin with the target subject directly.
ALWAYS begin with the earliest missing MANDATORY prerequisite.

WORKFLOW (reason internally, then output JSON)
----------------------------------------------
1. Identify target and stated/measured knowledge.
2. Build a prerequisite dependency graph for {profile.subject}.
3. Determine the learner's starting point using diagnostic mastery
   (authoritative) or stated prior knowledge, else Unknown.
4. Prerequisite gate: no topic may be scheduled before its mandatory
   prerequisites.
5. Minimum viable prerequisites: include only what fits.
6. Total budget = {total_hours} hours. The roadmap must fit.
7. Adapt depth to time.
8. Prioritize concepts that unlock many future concepts.
9. Organize into phases (Foundations, Prerequisites, Core,
   Intermediate, Application, Project).
10. Assign each week to a phase via the "phase" field.
11. Compress or skip prerequisites that are already mastered.
12. Every day from 1 through {profile.duration_days} appears exactly
    once. No gaps, no duplicates.

RESOURCE RULES (PREFERRED)
--------------------------
For every subtopic, provide AT LEAST THREE resources:
    (1) a video URL,
    (2) a documentation/article URL,
    (3) a course/textbook URL.
Prefer direct content URLs. A search URL is acceptable as a last
resort. NEVER repeat the same URL more than twice in the roadmap.

CURRICULUM STRUCTURE
--------------------
Return ONLY valid JSON:

{{
  "learner_analysis": {{
    "starting_point": "short phrase",
    "detected_gaps": ["..."],
    "skipped": ["..."],
    "scope_warning": "",
    "total_budget_hours": {total_hours}
  }},
  "prerequisite_map": {{
    "graph": [
      {{ "concept": "...", "prerequisites": ["..."], "classification": "A" }}
    ]
  }},
  "weeks": [
    {{
      "week_number": 1,
      "week_title": "...",
      "phase": "Foundations",
      "goal": "...",
      "difficulty": 1,
      "prerequisites": ["..."],
      "dependency_weeks": [],
      "learning_objectives": ["..."],
      "days": [
        {{
          "day_number": 1,
          "title": "...",
          "goal": "...",
          "subtopics": [
            {{
              "subtopic_id": "week1_day1_subtopic1",
              "title": "...",
              "description": "...",
              "estimated_hours": 1.0,
              "learning_objectives": ["..."],
              "resources": [
                {{ "title": "...", "type": "video",         "url": "https://...", "purpose": "..." }},
                {{ "title": "...", "type": "documentation", "url": "https://...", "purpose": "..." }},
                {{ "title": "...", "type": "course",        "url": "https://...", "purpose": "..." }}
              ],
              "practice_tasks": ["..."]
            }}
          ],
          "checkpoint": "..."
        }}
      ]
    }}
  ]
}}

STRICT VALIDATION
-----------------
- Exactly {profile.duration_days} learning days across all weeks.
- Day numbers cover 1..{profile.duration_days} without gaps or duplicates.
- Every day has ≥1 subtopic.
- Every subtopic has a title and estimated_hours > 0.
- Every subtopic MUST have ≥3 resources.
- Every week has a "phase" field.
- Do NOT output markdown.
"""

    # ------------------------------------------------------------------
    # Subject family detection
    # ------------------------------------------------------------------

    _STRICT_STANDALONE_ACRONYMS = {"ml", "ai"}

    _FAMILY_KEYWORDS = {
        "java_backend": [
            "java", "spring", "springboot", "spring boot", "jvm", "maven", "gradle",
            "backend", "microservice", "jpa", "hibernate", "kotlin", "jdbc", "servlet"
        ],
        "web_dev": [
            "react", "vue", "angular", "html", "html5", "css", "css3", "frontend",
            "javascript", "typescript", "node", "nodejs", "npm", "web development",
            "web design", "dom", "rest api", "tailwind"
        ],
        "data_science": [
            "data science", "data analysis", "pandas", "sql", "statistics", "analytics",
            "tableau", "power bi", "numpy", "database", "relational"
        ],
        "programming": [
            "python", "c++", "golang", "c#", "programming", "coding", "software",
            "developer", "oop", "object-oriented", "data structures", "algorithms",
            "recursion", "control flow", "inheritance", "polymorphism"
        ],
        "machine_learning": [
            "machine learning", "artificial intelligence", "deep learning", "neural network",
            "neural", "llm", "nlp", "computer vision", "tensorflow", "pytorch", "scikit-learn",
            "reinforcement learning", "supervised learning", "unsupervised learning", "ml", "ai"
        ],
    }

    @classmethod
    def _detect_subject_family(cls, subject):
        s = (subject or "").lower()
        # Evaluate families in specific order to prevent false positives
        for family in ("java_backend", "web_dev", "data_science", "programming", "machine_learning"):
            for kw in cls._FAMILY_KEYWORDS[family]:
                if kw in cls._STRICT_STANDALONE_ACRONYMS:
                    if re.search(rf"\b{re.escape(kw)}\b", s):
                        return family
                elif len(kw) <= 4:
                    if re.search(rf"\b{re.escape(kw)}", s):
                        return family
                else:
                    if kw in s:
                        return family
        return "general"

    @classmethod
    def _family_hint(cls, family):
        hints = {
            "machine_learning": "Focus on: Python syntax, NumPy, pandas, statistics, probability, linear algebra.",
            "java_backend": "Focus on: Java OOP, HTTP, REST, dependency injection, Maven/Gradle, SQL.",
            "web_dev": "Focus on: HTML, CSS, JavaScript, DOM, HTTP, npm.",
            "data_science": "Focus on: Python, pandas groupby, SQL, statistics, spreadsheet formulas.",
            "programming": "Focus on: variables, control flow, functions, basic OOP, git.",
            "general": "Focus on prior exposure, tools, mathematical requirements, study readiness.",
        }
        return hints.get(family, hints["general"])

    # ------------------------------------------------------------------
    # Curriculum validation
    # ------------------------------------------------------------------

    @classmethod
    def _validate_curriculum(cls, payload, profile, knowledge_state):
        weeks = payload.get("weeks")
        if not isinstance(weeks, list) or not weeks:
            raise ValueError("curriculum must contain non-empty weeks")

        learner_analysis = payload.get("learner_analysis") or {}
        prerequisite_map = payload.get("prerequisite_map") or {}
        if not isinstance(learner_analysis, dict):
            learner_analysis = {}
        if not isinstance(prerequisite_map, dict):
            prerequisite_map = {}

        normalized_weeks = []
        all_urls = []

        for raw_week in weeks:
            if not isinstance(raw_week, dict):
                raise ValueError("invalid week")
            week_number = int(raw_week.get("week_number", 0))
            if week_number <= 0:
                raise ValueError("invalid week number")

            phase = str(raw_week.get("phase", "")).strip() or "Core"
            days = raw_week.get("days")
            if not isinstance(days, list) or not days:
                raise ValueError(f"week {week_number} has no days")

            normalized_days = []

            for raw_day in days:
                if not isinstance(raw_day, dict):
                    raise ValueError("invalid day")
                day_number = int(raw_day.get("day_number", 0))
                if not 1 <= day_number <= profile.duration_days:
                    raise ValueError(f"invalid day number: {day_number}")

                subtopics = raw_day.get("subtopics")
                if not isinstance(subtopics, list) or not subtopics:
                    raise ValueError(f"day {day_number} has no subtopics")

                normalized_subtopics = []

                for sub_index, raw_sub in enumerate(subtopics, 1):
                    if not isinstance(raw_sub, dict):
                        raise ValueError("invalid subtopic")
                    title = str(raw_sub.get("title", "")).strip()
                    if not title:
                        raise ValueError(f"day {day_number} contains empty subtopic")
                    est_hours = float(raw_sub.get("estimated_hours", 0))
                    if est_hours <= 0:
                        raise ValueError(f"subtopic '{title}' has invalid hours")

                    objectives = [str(x).strip() for x in raw_sub.get("learning_objectives", []) if str(x).strip()]
                    resources = cls._validate_resources(raw_sub.get("resources", []))
                    if len(resources) < 3:
                        resources = cls._pad_resources(resources, profile.subject, title)

                    for r in resources:
                        all_urls.append(r["url"])

                    practice_tasks = [str(x).strip() for x in raw_sub.get("practice_tasks", []) if str(x).strip()]

                    normalized_subtopics.append({
                        "subtopic_id": str(raw_sub.get("subtopic_id", f"week{week_number}_day{day_number}_sub{sub_index}")),
                        "title": title,
                        "description": str(raw_sub.get("description", "")).strip(),
                        "estimated_hours": est_hours,
                        "learning_objectives": objectives,
                        "resources": resources,
                        "practice_tasks": practice_tasks,
                    })

                normalized_days.append({
                    "day_number": day_number,
                    "title": str(raw_day.get("title", f"Day {day_number}")).strip(),
                    "goal": str(raw_day.get("goal", "")).strip(),
                    "subtopics": normalized_subtopics,
                    "checkpoint": str(raw_day.get("checkpoint", "")).strip(),
                })

            normalized_days.sort(key=lambda d: d["day_number"])

            normalized_weeks.append({
                "week_number": week_number,
                "week_title": str(raw_week.get("week_title", f"Week {week_number}")).strip(),
                "phase": phase,
                "goal": str(raw_week.get("goal", "")).strip(),
                "difficulty": max(1, min(5, int(raw_week.get("difficulty", 1)))),
                "prerequisites": [str(x).strip() for x in raw_week.get("prerequisites", []) if str(x).strip()],
                "dependency_weeks": [int(x) for x in raw_week.get("dependency_weeks", []) if str(x).strip()],
                "learning_objectives": [str(x).strip() for x in raw_week.get("learning_objectives", []) if str(x).strip()],
                "resources": cls._validate_resources(raw_week.get("resources", [])),
                "days": normalized_days,
            })

        normalized_weeks.sort(key=lambda w: w["week_number"])

        all_days = [d["day_number"] for w in normalized_weeks for d in w["days"]]
        expected_days = list(range(1, profile.duration_days + 1))
        if sorted(all_days) != expected_days:
            raise ValueError("curriculum must contain exactly one entry for every requested day")
        if len(set(all_days)) != len(all_days):
            raise ValueError("duplicate curriculum day detected")

        if len(all_urls) != len(set(all_urls)):
            from collections import Counter
            counts = Counter(all_urls)
            worst = max(counts.values())
            if worst >= 8:
                raise ValueError("same resource URL repeated 8+ times")

        all_titles = []
        for w in normalized_weeks:
            for d in w["days"]:
                for s in d["subtopics"]:
                    all_titles.append(s["title"].lower())
        if all_titles:
            from collections import Counter
            tc = Counter(all_titles)
            if max(tc.values()) >= 3:
                raise ValueError("subtopic title repeated 3+ times")

        topics = []
        for week in normalized_weeks:
            topic_id = f"week_{week['week_number']:02d}"
            total_hours = sum(float(s["estimated_hours"]) for d in week["days"] for s in d["subtopics"])
            previous_topic_id = f"week_{week['week_number'] - 1:02d}" if week["week_number"] > 1 else None
            prerequisites = list(week["prerequisites"])
            dependencies = list(week["dependency_weeks"])
            if previous_topic_id and previous_topic_id not in dependencies:
                dependencies.append(previous_topic_id)
            topics.append(Topic(
                topic_id=topic_id,
                title=week["week_title"],
                description=week["goal"],
                difficulty=week["difficulty"],
                estimated_hours=round(total_hours, 2),
                prerequisites=prerequisites,
                learning_objectives=week["learning_objectives"],
                practice_questions=[],
                resources=week["resources"],
                dependencies=dependencies,
                optional=False,
                week_number=week["week_number"],
                week_title=week["week_title"],
                days=week["days"],
            ))

        learner_analysis.setdefault("starting_point", "")
        learner_analysis.setdefault("detected_gaps", [])
        learner_analysis.setdefault("skipped", [])
        learner_analysis.setdefault("scope_warning", "")
        learner_analysis.setdefault("total_budget_hours", profile.study_hours_per_day * profile.duration_days)
        prerequisite_map.setdefault("graph", [])

        return topics, learner_analysis, prerequisite_map

    @staticmethod
    def _is_search_url(url):
        u = (url or "").lower()
        return (
            "google.com/search" in u
            or "youtube.com/results" in u
            or "scholar.google" in u
            or "bing.com/search" in u
            or "duckduckgo.com" in u
        )

    @staticmethod
    def _validate_resources(resources):
        if not isinstance(resources, list):
            return []
        valid = []
        for r in resources:
            if not isinstance(r, dict):
                continue
            url = str(r.get("url", "")).strip()
            if not url.startswith(("https://", "http://")):
                continue
            entry = {
                "title": str(r.get("title", "Learning resource")).strip(),
                "type": str(r.get("type", "website")).strip(),
                "url": url,
                "purpose": str(r.get("purpose", "")).strip(),
            }
            if OllamaRoadmapClient._is_search_url(url):
                entry["is_search"] = True
            valid.append(entry)
        return valid

    @classmethod
    def _pad_resources(cls, existing, subject, subtopic):
        result = list(existing)
        seen = {r["url"] for r in result}
        base_q = f"{subject} {subtopic}".strip()
        q_url = quote_plus(base_q)
        candidates = [
            {"title": f"One-shot video: {subtopic}", "type": "video", "url": f"https://www.youtube.com/results?search_query={q_url}+one+shot", "purpose": f"A single video that covers {subtopic} end-to-end.", "is_search": True},
            {"title": f"Documentation: {subtopic}", "type": "documentation", "url": f"https://www.google.com/search?q={q_url}+documentation", "purpose": f"Official docs for {subtopic}.", "is_search": True},
            {"title": f"Course / long-form: {subtopic}", "type": "course", "url": f"https://www.google.com/search?q={q_url}+course+OR+tutorial", "purpose": f"A structured course on {subtopic}.", "is_search": True},
        ]
        for c in candidates:
            if len(result) >= 3:
                break
            if c["url"] in seen:
                continue
            seen.add(c["url"])
            result.append(c)
        return result

    @staticmethod
    def _extract_json(text):
        if not isinstance(text, str):
            raise ValueError("Ollama response is not text")
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError("Ollama did not return a JSON object")
        return match.group(0)

    # ------------------------------------------------------------------
    # Fallback curriculum (unchanged, machine learning + generic)
    # ------------------------------------------------------------------

    @classmethod
    def _fallback(cls, profile, knowledge_state):
        subject_lower = profile.subject.lower()
        if "machine learning" in subject_lower or subject_lower in {"ml", "machine-learning", "machinelearning"}:
            return cls._fallback_machine_learning(profile, knowledge_state)
        return cls._fallback_generic(profile, knowledge_state)

    @classmethod
    def _fallback_machine_learning(cls, profile, knowledge_state):
        stated = {s.strip().lower() for s in profile.prior_knowledge if str(s).strip()}
        python_known = any("python" in s for s in stated)
        numpy_known = any("numpy" in s for s in stated)
        pandas_known = any("pandas" in s for s in stated)

        diag_python = (knowledge_state or {}).get("Python")
        diag_numpy = (knowledge_state or {}).get("NumPy")
        diag_pandas = (knowledge_state or {}).get("Pandas")

        python_known = (diag_python is not None and diag_python >= 0.6) or (diag_python is None and python_known)
        numpy_known = (diag_numpy is not None and diag_numpy >= 0.6) or (diag_numpy is None and numpy_known and python_known)
        pandas_known = (diag_pandas is not None and diag_pandas >= 0.6) or (diag_pandas is None and pandas_known and python_known and numpy_known)

        if not python_known:
            tier = 1
            starting = "Python basics"
        elif not (numpy_known and pandas_known):
            tier = 2
            starting = "NumPy & Pandas"
        else:
            tier = 3
            starting = "Statistics & probability"

        weeks = cls._ml_weeks(tier)
        topics = cls._build_fallback_topics(profile, weeks)
        total_budget = profile.study_hours_per_day * profile.duration_days
        learner_analysis = {
            "starting_point": starting,
            "detected_gaps": cls._ml_gaps(python_known, numpy_known, pandas_known),
            "skipped": cls._ml_skipped(python_known, numpy_known, pandas_known),
            "scope_warning": "",
            "total_budget_hours": total_budget,
        }
        prereq_map = {"graph": [
            {"concept": "Machine Learning", "prerequisites": ["Python", "NumPy", "Pandas", "Statistics", "Probability", "Algebra"], "classification": "A"},
            {"concept": "NumPy", "prerequisites": ["Python"], "classification": "A"},
            {"concept": "Pandas", "prerequisites": ["Python", "NumPy"], "classification": "A"},
            {"concept": "Statistics", "prerequisites": ["Algebra"], "classification": "A"},
            {"concept": "Python", "prerequisites": [], "classification": "A"},
        ]}
        return topics, learner_analysis, prereq_map

    @classmethod
    def _ml_weeks(cls, tier):
        python_weeks = [
            (f"Python Foundations", 1, "Build the Python and programming foundation required for any ML work.", [
                ("Python basics: variables and data types", "Understand Python variables and basic types.", ["Create and print variables.", "Distinguish int, float, str, bool."], [("Python tutorial", "website", "https://docs.python.org/3/tutorial/", "Official tutorial.")], ["Write a script printing five variables of different types."]),
                ("Python control flow", "Write Python code that makes decisions and repeats work.", ["Use if/elif/else.", "Use for and while loops."], [("Real Python loops", "website", "https://realpython.com/python-for-loop/", "Practical loops guide.")], ["Print the first 20 even numbers with a loop."]),
                ("Python functions and data structures", "Write reusable functions and use lists and dicts.", ["Define functions.", "Use lists and dicts."], [("Python data structures", "website", "https://docs.python.org/3/tutorial/datastructures.html", "Official reference.")], ["Write a function that returns the average of a list."]),
            ]),
        ]
        numpy_pandas = (
            "NumPy & Pandas", 2, "Learn the numerical and tabular libraries every ML workflow uses.", [
                ("NumPy arrays", "Understand arrays, shapes, indexing, vectorized ops.", ["Create and reshape arrays."], [("NumPy documentation", "website", "https://numpy.org/doc/stable/", "Official reference.")], ["Create an array and perform five operations."]),
                ("Pandas Series and DataFrames", "Work with structured tabular data.", ["Create and inspect DataFrames."], [("Pandas documentation", "website", "https://pandas.pydata.org/docs/", "Official reference.")], ["Load a CSV into Pandas."]),
            ],
        )
        stats = (
            "Statistics & Probability", 3, "Build the statistical reasoning for ML.", [
                ("Descriptive statistics", "Understand central tendency, spread, distribution.", ["Calculate mean, median, variance."], [("Khan Academy statistics", "course", "https://www.khanacademy.org/math/statistics-probability", "Statistics fundamentals.")], ["Calculate summary statistics for a dataset."]),
                ("Probability fundamentals", "Understand conditional probability.", ["Explain conditional probability."], [("Khan Academy probability", "course", "https://www.khanacademy.org/math/statistics-probability/probability-library", "Probability fundamentals.")], ["Solve five conditional-probability examples."]),
            ],
        )
        ml_found = (
            "Machine Learning Foundations", 3, "Understand the ML workflow and evaluate models.", [
                ("ML workflow and problem framing", "Translate a real problem into an ML task.", ["Distinguish classification and regression."], [("Scikit-learn user guide", "website", "https://scikit-learn.org/stable/user_guide.html", "Official workflow reference.")], ["Frame three ML problems."]),
                ("Train-test split and evaluation", "Understand reliable model evaluation.", ["Explain train/test data.", "Interpret accuracy, precision, recall."], [("Scikit-learn evaluation", "website", "https://scikit-learn.org/stable/modules/model_evaluation.html", "Official metrics.")], ["Calculate a confusion matrix."]),
            ],
        )
        if tier == 1:
            return python_weeks + [numpy_pandas, stats, ml_found]
        if tier == 2:
            return [numpy_pandas, stats, ml_found]
        return [stats, ml_found]

    @classmethod
    def _ml_gaps(cls, py, np, pd):
        gaps = []
        if not py: gaps.append("Python programming")
        if not np: gaps.append("NumPy")
        if not pd: gaps.append("Pandas")
        return gaps

    @classmethod
    def _ml_skipped(cls, py, np, pd):
        out = []
        if py: out.append("Python basics")
        if np: out.append("NumPy")
        if pd: out.append("Pandas")
        return out

    @classmethod
    def _fallback_generic(cls, profile, knowledge_state):
        weeks = [
            (f"{profile.subject} Foundations", 1, f"Foundations of {profile.subject}.", [
                ("Fundamental concepts", f"Understand the foundations of {profile.subject}.", ["Explain the foundations."], [], ["Create a concept map."]),
                ("Guided practice", "Apply foundational ideas.", ["Apply basic concepts."], [], ["Complete a guided exercise."]),
            ]),
            (f"Core {profile.subject}", 2, f"Practical knowledge of {profile.subject}.", [
                ("Core methods", f"Learn the main methods in {profile.subject}.", ["Describe the main methods."], [], ["Compare two methods."]),
                ("Applied practice", "Apply methods to practical problems.", ["Apply core methods."], [], ["Complete an applied problem."]),
            ]),
            (f"Advanced {profile.subject}", 3, f"Advanced understanding of {profile.subject}.", [
                ("Advanced concepts", "Study advanced concepts.", ["Explain advanced concepts."], [], ["Solve an advanced exercise."]),
            ]),
            (f"{profile.subject} Project", 4, "Practical project integration.", [
                ("Project work", "Plan and complete a practical project.", ["Apply the major concepts learned."], [], ["Complete the project."]),
            ]),
        ]
        topics = cls._build_fallback_topics(profile, weeks)
        total_budget = profile.study_hours_per_day * profile.duration_days
        learner_analysis = {
            "starting_point": "Foundations",
            "detected_gaps": [f"Foundational {profile.subject} concepts"],
            "skipped": [],
            "scope_warning": "",
            "total_budget_hours": total_budget,
        }
        prereq_map = {"graph": [
            {"concept": profile.subject, "prerequisites": ["Foundations"], "classification": "A"},
        ]}
        return topics, learner_analysis, prereq_map

    @classmethod
    def _build_fallback_topics(cls, profile, definitions):
        duration = profile.duration_days
        week_count = max(1, (duration + 6) // 7)
        topics = []
        for week_number in range(1, week_count + 1):
            definition_index = min(week_number - 1, len(definitions) - 1)
            title, difficulty, goal, subtopic_defs = definitions[definition_index]
            start_day = (week_number - 1) * 7 + 1
            end_day = min(duration, week_number * 7)
            days = []
            for day_number in range(start_day, end_day + 1):
                relative_day = day_number - start_day
                base_index = relative_day % len(subtopic_defs)
                (st, sd, objs, _pref, practice) = subtopic_defs[base_index]
                if relative_day >= len(subtopic_defs):
                    phase = relative_day - len(subtopic_defs)
                    if phase % 3 == 0:
                        dt = f"{st} — Guided Practice"
                        dg = f"Practice {st} with guidance."
                        do = objs + ["Apply without step-by-step guidance."]
                        dp = practice + ["Complete one independent practice problem."]
                    elif phase % 3 == 1:
                        dt = f"{st} — Review"
                        dg = f"Review {st}."
                        do = objs + ["Explain without notes."]
                        dp = practice + ["Write a short explanation from memory."]
                    else:
                        dt = f"{st} — Challenge"
                        dg = f"Solve a challenging {st} problem."
                        do = objs + ["Apply to an unfamiliar problem."]
                        dp = practice + ["Solve one challenge problem independently."]
                else:
                    dt, dg, do, dp = st, sd, objs, practice
                subtopic_id = f"week{week_number}_day{day_number}_subtopic1"
                daily_hours = max(0.5, profile.study_hours_per_day)
                days.append({
                    "day_number": day_number, "title": dt, "goal": dg,
                    "subtopics": [{
                        "subtopic_id": subtopic_id, "title": dt, "description": dg,
                        "estimated_hours": round(daily_hours, 2),
                        "learning_objectives": do,
                        "resources": cls._fallback_resources(profile.subject, st),
                        "practice_tasks": dp,
                    }],
                    "checkpoint": f"Checkpoint: explain {st}, complete the practice task, note anything to review.",
                })
            total_hours = sum(float(s["estimated_hours"]) for d in days for s in d["subtopics"])
            dependencies = [] if week_number == 1 else [f"week_{week_number - 1:02d}"]
            topics.append(Topic(
                topic_id=f"week_{week_number:02d}", title=title, description=goal,
                difficulty=difficulty, estimated_hours=round(total_hours, 2),
                prerequisites=[] if week_number == 1 else [definitions[min(week_number - 2, len(definitions) - 1)][0]],
                learning_objectives=[f"Understand {title}."], practice_questions=[],
                resources=[], dependencies=dependencies, optional=False,
                week_number=week_number, week_title=title, days=days,
            ))
        return topics

    @staticmethod
    def _fallback_resources(subject, subtopic):
        base_q = f"{subject} {subtopic}".strip()
        q_url = quote_plus(base_q)
        return [
            {"title": f"One-shot video: {subtopic}", "type": "video", "url": f"https://www.youtube.com/results?search_query={q_url}+one+shot", "purpose": f"A single video that covers {subtopic} end-to-end.", "is_search": True},
            {"title": f"Documentation: {subtopic}", "type": "documentation", "url": f"https://www.google.com/search?q={q_url}+documentation", "purpose": f"Official docs for {subtopic}.", "is_search": True},
            {"title": f"Course: {subtopic}", "type": "course", "url": f"https://www.google.com/search?q={q_url}+course+OR+tutorial", "purpose": f"A structured tutorial on {subtopic}.", "is_search": True},
        ]

    # ------------------------------------------------------------------
    # Fallback quiz (deterministic & topic-aware)
    # ------------------------------------------------------------------

    @classmethod
    def _fallback_quiz(cls, topic: str, count: int) -> list[dict]:
        """
        Generate deterministic questions matched directly to the subject family of the topic.
        Guarantees that a Java or OOP topic never receives Machine Learning questions.
        """
        family = cls._detect_subject_family(topic)

        if family == "java_backend":
            bank = cls._java_quiz_bank()
            label = "Java & Backend"
        elif family == "web_dev":
            bank = cls._web_quiz_bank()
            label = "Web Development"
        elif family == "data_science":
            bank = cls._data_science_quiz_bank()
            label = "Data Science"
        elif family == "programming":
            bank = cls._programming_quiz_bank()
            label = "Core Programming & OOP"
        elif family == "machine_learning":
            bank = cls._machine_learning_quiz_bank()
            label = "Machine Learning"
        else:
            bank = cls._dynamic_topic_quiz_bank(topic)
            label = f"{topic or 'General'} foundational"

        repeated = (bank * ((count + len(bank) - 1) // len(bank)))[:count]
        return [
            {
                "question": q,
                "options": opts,
                "answer": ans,
                "explanation": expl,
                "source": f"IALA {label} question bank",
            }
            for q, opts, ans, expl in repeated
        ]

    @staticmethod
    def _java_quiz_bank() -> list[tuple[str, list[str], int, str]]:
        return [
            (
                "In Java, what is the primary role of the Java Virtual Machine (JVM)?",
                [
                    "Executing compiled Java bytecode on the host platform",
                    "Compiling Java source code files (.java) into bytecode",
                    "Providing a graphical user interface builder",
                    "Managing remote HTTP network connections exclusively",
                ],
                0,
                "The JVM loads, verifies, and executes Java bytecode (.class files) via an interpreter and JIT compiler.",
            ),
            (
                "Which OOP principle is demonstrated by declaring instance variables private and providing public getters and setters?",
                [
                    "Encapsulation",
                    "Runtime Polymorphism",
                    "Multiple Inheritance",
                    "Dynamic Dispatch",
                ],
                0,
                "Encapsulation bundles data and methods while restricting direct access to object internals via access modifiers.",
            ),
            (
                "In Java, which keyword is used by a class to inherit from a superclass?",
                [
                    "extends",
                    "implements",
                    "inherits",
                    "super",
                ],
                0,
                "A Java class uses 'extends' to inherit state and behavior from a single superclass, and 'implements' for interfaces.",
            ),
            (
                "What happens in Java when an object is no longer referenced anywhere in the application?",
                [
                    "It becomes eligible for automatic garbage collection",
                    "It is immediately destroyed and deallocated synchronously",
                    "A NullPointerException is thrown by the runtime",
                    "The JVM terminates with an OutOfMemoryError",
                ],
                0,
                "Java's garbage collector identifies and reclaims memory allocated to objects that are no longer reachable.",
            ),
            (
                "Which Java collection preserves insertion order and allows fast index-based retrieval?",
                [
                    "ArrayList",
                    "HashSet",
                    "HashMap",
                    "PriorityQueue",
                ],
                0,
                "ArrayList is an ordered, resizable array-based list supporting fast random access by index.",
            ),
            (
                "In Java method overloading, how must overloaded methods differ from one another?",
                [
                    "In their parameter list (number, types, or order of arguments)",
                    "Only in their return type",
                    "Only by having different access modifiers (e.g. public vs private)",
                    "By being placed in separate packages",
                ],
                0,
                "Method overloading requires the same method name with different parameter signatures within the same class.",
            ),
            (
                "What is the key distinction between checked and unchecked exceptions in Java?",
                [
                    "Checked exceptions are verified at compile-time, while unchecked exceptions subclass RuntimeException",
                    "Unchecked exceptions must always be caught using try-catch blocks",
                    "Checked exceptions only occur during hardware failures",
                    "There is no functional distinction in Java exception handling",
                ],
                0,
                "Checked exceptions (subclasses of Exception excluding RuntimeException) must be declared with 'throws' or caught.",
            ),
            (
                "What does the 'static' keyword on a Java method or variable indicate?",
                [
                    "The member belongs to the class itself rather than any individual instance",
                    "The member cannot be reassigned or modified after initialization",
                    "The member can only be accessed from subclasses",
                    "The member is stored on external persistent disk storage",
                ],
                0,
                "Static members belong to the class namespace and are shared across all instances of that class.",
            ),
            (
                "Which pair of methods must be consistently overridden to use custom objects as keys in a Java HashMap?",
                [
                    "equals() and hashCode()",
                    "compareTo() and toString()",
                    "clone() and finalize()",
                    "serialize() and deserialize()",
                ],
                0,
                "Hash-based collections require consistent equals() and hashCode() implementations to locate bucket entries correctly.",
            ),
            (
                "How is runtime polymorphism primarily achieved in Java?",
                [
                    "By overriding superclass or interface methods and resolving calls dynamically",
                    "By overloading multiple methods in the same class",
                    "By marking classes and variables with the final keyword",
                    "By importing static utility methods",
                ],
                0,
                "Runtime polymorphism uses method overriding and dynamic method dispatch to invoke the subclass implementation.",
            ),
            (
                "Why are Java Strings immutable (cannot be modified after creation)?",
                [
                    "For thread safety, security, and string pool caching efficiency",
                    "Because Java does not support heap memory allocation",
                    "To prevent methods from returning String values",
                    "Because strings can only contain ASCII characters",
                ],
                0,
                "String immutability ensures security, thread safety without synchronization, and enables the Java String Constant Pool.",
            ),
            (
                "What is the purpose of the 'finally' block in Java exception handling?",
                [
                    "To execute cleanup logic whether an exception is thrown, caught, or not thrown at all",
                    "To retry the try-block if an exception occurs",
                    "To suppress all exceptions without logging them",
                    "To execute only when an unhandled exception crashes the thread",
                ],
                0,
                "The finally block always executes after try and catch blocks, making it ideal for releasing resources like streams or connections.",
            ),
        ]

    @staticmethod
    def _web_quiz_bank() -> list[tuple[str, list[str], int, str]]:
        return [
            (
                "What is the primary benefit of using semantic HTML elements like <main>, <nav>, and <article>?",
                [
                    "Improving accessibility, SEO, and document structure readability",
                    "Automatically applying responsive CSS styling",
                    "Speeding up JavaScript execution in the browser",
                    "Preventing SQL injection attacks",
                ],
                0,
                "Semantic HTML tags clearly describe their meaning to both the browser and screen readers.",
            ),
            (
                "In the CSS Box Model, what is the correct order of layers from inside to outside?",
                [
                    "Content, Padding, Border, Margin",
                    "Content, Margin, Border, Padding",
                    "Padding, Content, Border, Margin",
                    "Margin, Border, Content, Padding",
                ],
                0,
                "The box model consists of content at the core, surrounded by padding, then border, and finally external margin.",
            ),
            (
                "In CSS Flexbox, which property aligns items along the primary (main) axis?",
                [
                    "justify-content",
                    "align-items",
                    "align-content",
                    "flex-direction",
                ],
                0,
                "justify-content defines the alignment of items along the main axis of the current flex line.",
            ),
            (
                "What is event bubbling in JavaScript?",
                [
                    "An event triggers on the innermost target element and propagates up through its parent elements",
                    "An event immediately reloads the browser window",
                    "An event triggers on the window object and moves downward only",
                    "A memory leak caused by unremoved event listeners",
                ],
                0,
                "Event bubbling is the phase where an event propagates upward from the target element through ancestors to Document.",
            ),
            (
                "Which HTTP method is idempotent and intended for retrieving resources without side effects?",
                [
                    "GET",
                    "POST",
                    "PATCH",
                    "CONNECT",
                ],
                0,
                "GET requests retrieve data without modifying server state and are safe and idempotent by definition.",
            ),
            (
                "In JavaScript, what does a Promise represent?",
                [
                    "An eventual completion or failure of an asynchronous operation and its resulting value",
                    "A synchronous blocking function call",
                    "A permanent websocket connection to the server",
                    "An HTML DOM element waiting to render",
                ],
                0,
                "A Promise is a proxy for a value not necessarily known when the promise is created, handling async results.",
            ),
            (
                "What is the main purpose of Cross-Origin Resource Sharing (CORS)?",
                [
                    "Allowing servers to specify which external origins are permitted to access their resources",
                    "Minifying JavaScript bundles for production",
                    "Encrypting local storage data in the client",
                    "Compressing images before transferring over HTTP",
                ],
                0,
                "CORS uses HTTP headers to tell browsers whether a web application can access resources from a different origin.",
            ),
            (
                "What is the key difference between localStorage and sessionStorage in web browsers?",
                [
                    "localStorage persists across browser sessions, while sessionStorage is cleared when the tab closes",
                    "localStorage can store binary files, while sessionStorage cannot",
                    "sessionStorage is sent to the server on every HTTP request automatically",
                    "localStorage is limited to 1 KB of data",
                ],
                0,
                "localStorage data has no expiration time; sessionStorage data is cleared when the page session/tab ends.",
            ),
        ]

    @staticmethod
    def _data_science_quiz_bank() -> list[tuple[str, list[str], int, str]]:
        return [
            (
                "In SQL, which clause is used to filter groups created by a GROUP BY statement?",
                [
                    "HAVING",
                    "WHERE",
                    "ORDER BY",
                    "LIMIT",
                ],
                0,
                "WHERE filters individual rows before grouping; HAVING filters aggregated groups after GROUP BY.",
            ),
            (
                "What is the difference between an INNER JOIN and a LEFT JOIN in relational databases?",
                [
                    "INNER JOIN returns only matching rows; LEFT JOIN returns all rows from the left table plus matches",
                    "LEFT JOIN deletes unreferenced rows from the right table",
                    "INNER JOIN can only join tables with identical column names",
                    "There is no difference between INNER and LEFT joins",
                ],
                0,
                "INNER JOIN retains rows present in both tables; LEFT JOIN keeps all left rows, filling unmatched right columns with NULL.",
            ),
            (
                "When a dataset contains extreme outliers, which metric of central tendency is most robust?",
                [
                    "Median",
                    "Mean",
                    "Standard Deviation",
                    "Variance",
                ],
                0,
                "The median is positional and unaffected by extreme outliers, whereas the mean can be heavily skewed.",
            ),
            (
                "In pandas, which method is typically used to filter rows based on conditional boolean logic?",
                [
                    "Boolean indexing / df[df['col'] > value]",
                    "df.sort_values()",
                    "df.describe()",
                    "df.to_csv()",
                ],
                0,
                "Boolean indexing evaluates a conditional expression per row and selects rows where the condition is True.",
            ),
            (
                "What is the primary purpose of feature scaling (e.g. Min-Max normalization or standardization)?",
                [
                    "Bringing features onto a comparable numerical scale so distance-based algorithms are not biased",
                    "Removing all duplicate rows from the dataset",
                    "Converting numeric columns into text strings",
                    "Encrypting sensitive database attributes",
                ],
                0,
                "Feature scaling prevents features with larger numerical magnitudes from dominating distance calculations or gradients.",
            ),
            (
                "What does a standard deviation of zero indicate about a dataset?",
                [
                    "All values in the dataset are identical",
                    "The dataset contains fifty percent negative values",
                    "The dataset has a normal distribution",
                    "The mean of the dataset must be zero",
                ],
                0,
                "Standard deviation measures spread around the mean; zero spread means every observation equals the mean.",
            ),
        ]

    @staticmethod
    def _programming_quiz_bank() -> list[tuple[str, list[str], int, str]]:
        return [
            (
                "What is the average time complexity of accessing an element in an array by its index?",
                [
                    "O(1) constant time",
                    "O(n) linear time",
                    "O(log n) logarithmic time",
                    "O(n^2) quadratic time",
                ],
                0,
                "Arrays use contiguous memory, allowing immediate calculation of any element's memory address in O(1) time.",
            ),
            (
                "Why must a recursive function include a well-defined base case?",
                [
                    "To terminate recursion and prevent an infinite loop or stack overflow",
                    "To allocate additional heap memory for the call stack",
                    "To convert the function into an iterative loop automatically",
                    "To allow the function to accept variable arguments",
                ],
                0,
                "Without a base case, recursive calls continue indefinitely until the call stack runs out of memory.",
            ),
            (
                "Which data structure operates on a Last-In, First-Out (LIFO) principle?",
                [
                    "Stack",
                    "Queue",
                    "Linked List",
                    "Binary Search Tree",
                ],
                0,
                "A stack pushes and pops items from the same top end, making the most recently added item the first to be removed.",
            ),
            (
                "In object-oriented programming, what does the Single Responsibility Principle (SRP) advocate?",
                [
                    "A class should have only one reason to change, focusing on a single cohesive responsibility",
                    "A program should only have a single class",
                    "Every method must accept exactly one parameter",
                    "Inheritance hierarchies must never exceed one level",
                ],
                0,
                "The Single Responsibility Principle ensures high cohesion and low coupling by keeping each class focused on one task.",
            ),
            (
                "What is the difference between mutable and immutable data types?",
                [
                    "Mutable objects can have their state modified in place; immutable objects cannot be altered once created",
                    "Mutable objects cannot be assigned to variables",
                    "Immutable objects consume no memory on the heap",
                    "Mutable objects are automatically synchronized across threads",
                ],
                0,
                "Mutations modify an object's internal state directly; modifying an immutable object produces a new instance.",
            ),
            (
                "What is a primary requirement for performing a Binary Search on a collection?",
                [
                    "The collection elements must be sorted in order",
                    "The collection must be a doubly linked list",
                    "All elements must be positive numbers",
                    "The collection must contain a power of two number of items",
                ],
                0,
                "Binary search repeatedly divides the search space in half based on comparison, which requires sorted elements.",
            ),
        ]

    @staticmethod
    def _machine_learning_quiz_bank() -> list[tuple[str, list[str], int, str]]:
        return [
            (
                "What is the primary purpose of a training set in machine learning?",
                [
                    "To fit model parameters and learn patterns from data",
                    "To measure final unbiased real-world generalization",
                    "To eliminate all noise and outliers from future inputs",
                    "To encrypt training records for database storage",
                ],
                0,
                "The training set is fed into learning algorithms to adjust weights and parameters.",
            ),
            (
                "Which situation most strongly indicates that a machine learning model is overfitting?",
                [
                    "Low training error but significantly higher test error",
                    "High error on both training and test datasets",
                    "Low error on both training and test datasets",
                    "The model uses too few features to capture trends",
                ],
                0,
                "Overfitting occurs when a model memorizes training noise and fails to generalize to unseen test data.",
            ),
            (
                "A classification model is used when the prediction target is:",
                [
                    "A discrete category or label",
                    "A continuous real-valued number",
                    "A missing database field",
                    "A network socket connection",
                ],
                0,
                "Classification predicts categorical class labels, whereas regression predicts continuous numbers.",
            ),
            (
                "Why is a test set held out and never used during training or hyperparameter tuning?",
                [
                    "To provide an unbiased estimate of generalization on unseen data",
                    "To reduce the computational time required for training",
                    "To automatically generate more training features",
                    "To balance skewed class distributions",
                ],
                0,
                "Evaluating on a held-out test set verifies how well the model performs on data it has never encountered.",
            ),
            (
                "Which metric is especially informative when evaluating classification on heavily imbalanced datasets?",
                [
                    "Precision and Recall (or F1-Score)",
                    "Raw Accuracy alone",
                    "Total number of columns",
                    "Epoch training duration",
                ],
                0,
                "When classes are skewed (e.g. 99% negative), raw accuracy is deceptive; precision and recall measure minority-class efficacy.",
            ),
            (
                "What does cross-validation primarily help a practitioner assess?",
                [
                    "Model stability and performance variance across multiple data splits",
                    "Whether dataset columns are encrypted",
                    "The maximum file size of the saved model weights",
                    "The CPU temperature during gradient updates",
                ],
                0,
                "K-fold cross-validation trains and validates across multiple subsets to ensure reliable performance estimates.",
            ),
            (
                "What is a feature in a machine learning dataset?",
                [
                    "An individual measurable input property or characteristic used by the model",
                    "The final predicted output label",
                    "A summary chart of model evaluation",
                    "A syntax error in the training pipeline",
                ],
                0,
                "Features are the input variables (columns) that describe each sample in a dataset.",
            ),
            (
                "Which is a sensible response when a machine learning model is underfitting?",
                [
                    "Increase model capacity, engineer richer features, or reduce regularization",
                    "Reduce training data volume and delete informative features",
                    "Increase regularization penalties to maximum",
                    "Remove the test set and train only on test data",
                ],
                0,
                "Underfitting indicates the model is too simple to capture the underlying patterns, requiring higher capacity or better features.",
            ),
        ]

    @staticmethod
    def _dynamic_topic_quiz_bank(topic: str) -> list[tuple[str, list[str], int, str]]:
        clean = (topic or "this subject").strip().replace("_", " ")
        return [
            (
                f"When working with {clean}, what is the foundational core objective?",
                [
                    f"Understanding and applying the fundamental principles and mechanics of {clean}",
                    f"Avoiding any structured practice with {clean}",
                    f"Replacing {clean} with unrelated tools without evaluation",
                    "Memorizing code without understanding core concepts",
                ],
                0,
                f"Mastery in {clean} requires internalizing its core principles and applying them systematically.",
            ),
            (
                f"Which approach represents a best practice when building solutions in {clean}?",
                [
                    "Writing modular, well-tested code with clear separation of concerns",
                    "Putting all logic into a single monolithic unmaintainable function",
                    "Skipping error handling and exception checks",
                    "Ignoring standard conventions and documentation",
                ],
                0,
                "Modularity, clarity, and robust error handling are universal best practices across software engineering.",
            ),
            (
                f"When debugging unexpected behavior related to {clean}, what is the recommended diagnostic step?",
                [
                    "Isolating the issue with targeted tests, inspecting inputs/outputs, and checking logs",
                    "Immediately rewriting the entire project from scratch",
                    "Disabling all logging and assertions",
                    "Assuming hardware failure before checking the code logic",
                ],
                0,
                "Systematic diagnosis involves isolating inputs, observing runtime state, and verifying expectations with tests.",
            ),
            (
                f"Why is understanding the underlying architecture of {clean} critical for production systems?",
                [
                    "It allows engineers to make informed performance, scaling, and maintainability trade-offs",
                    "It guarantees that applications will never require maintenance",
                    "It eliminates the need for team communication",
                    "It replaces the need for data backups",
                ],
                0,
                "Architectural understanding enables sound trade-off decisions regarding performance, security, and scalability.",
            ),
            (
                f"What is the risk of neglecting testing and validation when implementing {clean}?",
                [
                    "Undetected edge-case bugs, regressions, and reduced system reliability",
                    "Faster execution speed in production environments",
                    "Automatic generation of correct documentation",
                    "Guaranteed immunity from system failures",
                ],
                0,
                "Omitting thorough validation leads to regressions, unhandled edge cases, and brittle production software.",
            ),
            (
                f"In the context of {clean}, how does comprehensive documentation benefit engineering teams?",
                [
                    "It accelerates onboarding, reduces knowledge silos, and clarifies system design",
                    "It automatically fixes runtime exceptions",
                    "It prevents team members from modifying code",
                    "It replaces automated unit tests completely",
                ],
                0,
                "Documentation provides essential context on design decisions, APIs, and workflows for sustainable development.",
            ),
        ]