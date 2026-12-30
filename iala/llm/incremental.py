"""
Two-stage incremental roadmap generation with batched topic calls.

Stage 1 (one LLM call):
    Produce a week-level OUTLINE:
      - 1 entry per week
      - week title, phase, goal, and 4 topics
    Small output (~400 tokens), fast.

Stage 2 (parallel LLM calls, one per BATCH of 3 topics):
    For each batch of 3 topics, ask for:
      - description, objectives, resources (3 per topic), practice task
    Small output (~350 tokens per batch), highly parallelizable.

Resource policy:
    Local LLMs cannot reliably recall real video IDs or doc URLs. So every
    resource is normalized to a guaranteed-working URL:
      - Videos  -> youtube.com/results?search_query=...
      - Docs    -> known-safe domain (kept as-is) OR google.com/search?q=...
    All resources are tagged is_search=true where applicable.

Assembly (Python only):
    Combine outline + topic details into the exact JSON shape the
    validator expects. No LLM call in this step.
"""

import concurrent.futures
import json
import logging
from typing import Any, Callable
from urllib.parse import quote_plus

import requests

logger = logging.getLogger(__name__)


# =====================================================================
# Tunables
# =====================================================================

TOPICS_PER_BATCH = 3
BATCH_PARALLELISM = 5
TOPICS_PER_WEEK = 4


# =====================================================================
# Curated safe domains (kept as-is, no rewrite)
# =====================================================================

SAFE_DOC_DOMAINS = (
    "docs.python.org",
    "docs.oracle.com",
    "docs.spring.io",
    "spring.io",
    "developer.mozilla.org",
    "developer.android.com",
    "reactjs.org",
    "react.dev",
    "vuejs.org",
    "nodejs.org",
    "docs.djangoproject.com",
    "flask.palletsprojects.com",
    "numpy.org",
    "pandas.pydata.org",
    "scikit-learn.org",
    "matplotlib.org",
    "pytorch.org",
    "tensorflow.org",
    "keras.io",
    "www.khanacademy.org",
    "www.geeksforgeeks.org",
    "en.wikipedia.org",
    "www.w3schools.com",
    "roadmap.sh",
    "kubernetes.io",
    "docs.docker.com",
    "git-scm.com",
    "realpython.com",
    "www.freecodecamp.org",
    "developer.mozilla.org",
)


# =====================================================================
# Public entry point
# =====================================================================

def generate_incremental(
    client,
    profile,
    knowledge_state: dict[str, float] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
):
    """
    Generate a prerequisite-aware curriculum using two-stage batched LLM calls.

    Returns:
        (topics, source, learner_analysis, prerequisite_map)
    """

    def report(pct: int, msg: str):
        if progress_callback:
            try:
                progress_callback(pct, msg)
            except Exception:
                pass

    # ----------------------------------------------------------------
    # Step 0 — compute day distribution (deterministic)
    # ----------------------------------------------------------------

    duration_days = max(1, int(profile.duration_days))
    weeks_needed = max(1, (duration_days + 6) // 7)

    day_distribution = _compute_day_distribution(duration_days, weeks_needed)

    report(3, "Analyzing prerequisites...")

    # ----------------------------------------------------------------
    # STAGE 1 — outline call
    # ----------------------------------------------------------------

    try:
        outline = _call_outline(
            client, profile, knowledge_state, weeks_needed,
        )
    except Exception as exc:
        logger.warning(
            "Outline generation failed (%s), switching to deterministic pedagogical generator",
            exc,
        )
        report(20, "Generating structured pedagogical curriculum...")
        fallback_topics, learner_analysis, prereq_map = client._fallback(
            profile, knowledge_state,
        )
        report(100, "Roadmap generation complete")
        return (
            fallback_topics,
            "Deterministic pedagogical curriculum",
            learner_analysis,
            prereq_map,
        )

    llm_weeks = outline.get("weeks")
    if not isinstance(llm_weeks, list):
        llm_weeks = []

    weeks_spec = []

    for i in range(weeks_needed):

        llm_entry = (
            llm_weeks[i]
            if i < len(llm_weeks) and isinstance(llm_weeks[i], dict)
            else {}
        )

        start_day = sum(day_distribution[:i]) + 1
        day_count = day_distribution[i]

        topics_list = llm_entry.get("topics", []) or []
        if not isinstance(topics_list, list):
            topics_list = []

        topics_clean = [
            str(t).strip()
            for t in topics_list
            if str(t).strip()
        ][:TOPICS_PER_WEEK]

        if not topics_clean:
            topics_clean = [str(llm_entry.get("week_title", "Topic")).strip()]

        raw_week_title = str(
            llm_entry.get("week_title") or f"Week {i + 1}"
        ).strip()

        weeks_spec.append(
            {
                "week_number": i + 1,
                "week_title": _clean_week_title(
                    raw_week_title,
                    i + 1,
                    week_topics=topics_clean,
                    subject=profile.subject,
                ),
                "phase": str(
                    llm_entry.get("phase")
                    or _default_phase(i, weeks_needed)
                ).strip(),
                "goal": str(llm_entry.get("goal") or "").strip(),
                "day_count": day_count,
                "start_day": start_day,
                "end_day": start_day + day_count - 1,
                "topics": topics_clean,
            }
        )

    total_weeks = len(weeks_spec)

    learner_analysis = outline.get("learner_analysis", {}) or {}
    if isinstance(learner_analysis, dict):
        learner_analysis["starting_point"] = _clean_starting_point(
            str(learner_analysis.get("starting_point", ""))
        )

    report(20, f"Outline ready: {total_weeks} weeks")

    # ----------------------------------------------------------------
    # STAGE 2 — parallel batched topic calls
    # ----------------------------------------------------------------

    all_topics = []
    for w in weeks_spec:
        for t in w["topics"]:
            all_topics.append({"week": w, "topic": t})

    total_topics = len(all_topics)
    if total_topics == 0:
        raise ValueError("Outline produced zero topics")

    batches = []
    for i in range(0, total_topics, TOPICS_PER_BATCH):
        batches.append(all_topics[i : i + TOPICS_PER_BATCH])

    total_batches = len(batches)

    topic_details: dict[str, dict] = {}
    completed_batches = 0

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=BATCH_PARALLELISM
    ) as executor:

        futures = {
            executor.submit(
                _call_topic_batch_safe,
                client,
                profile,
                batch,
            ): batch
            for batch in batches
        }

        for future in concurrent.futures.as_completed(futures):

            batch = futures[future]
            results = future.result()

            if results is None:
                results = [
                    _topic_stub(profile, item["topic"])
                    for item in batch
                ]

            for idx, item in enumerate(batch):
                week = item["week"]
                topic = item["topic"]
                detail = (
                    results[idx]
                    if idx < len(results) and isinstance(results[idx], dict)
                    else _topic_stub(profile, topic)
                )
                key = f"w{week['week_number']}::{topic}"
                topic_details[key] = detail

            completed_batches += 1
            topics_done = min(
                completed_batches * TOPICS_PER_BATCH,
                total_topics,
            )
            pct = 20 + int((completed_batches / total_batches) * 65)
            report(pct, f"Fetching resources: {topics_done} of {total_topics}")

    report(88, "Assembling curriculum...")

    # ----------------------------------------------------------------
    # Assemble
    # ----------------------------------------------------------------

    weeks_payload = _assemble_weeks(weeks_spec, topic_details)

    payload = {
        "weeks": weeks_payload,
        "learner_analysis": learner_analysis,
        "prerequisite_map": outline.get(
            "prerequisite_map", {"graph": []}
        ) or {"graph": []},
    }

    # ----------------------------------------------------------------
    # Safety nets
    # ----------------------------------------------------------------

    payload = _renumber_whole_curriculum(payload, duration_days)
    payload = _sanitize_resources(payload, profile.subject)
    payload = _dedupe_resource_urls(payload)

    report(96, "Validating...")

    topics, learner_analysis_out, prerequisite_map = client._validate_curriculum(
        payload,
        profile,
        knowledge_state,
    )

    report(100, "Ready!")

    return (
        topics,
        "ollama (two-stage)",
        learner_analysis_out,
        prerequisite_map,
    )


# =====================================================================
# Resource sanitizer — the core of the "no dead links" guarantee
# =====================================================================

def _is_safe_doc(url: str) -> bool:
    u = (url or "").lower()
    return any(domain in u for domain in SAFE_DOC_DOMAINS)


def _video_search(topic: str, kind: str) -> str:
    """
    Build a YouTube search URL.

    kind is one of: "one shot", "playlist", "complete tutorial"
    """
    q = quote_plus(f"{topic} {kind}")
    return f"https://www.youtube.com/results?search_query={q}"


def _doc_search(topic: str) -> str:
    q = quote_plus(f"{topic} documentation")
    return f"https://www.google.com/search?q={q}"


def _sanitize_resources(payload: dict, subject: str) -> dict:
    """
    Guarantee that every resource is either:
      - a known-safe documentation domain (docs.*, MDN, spring.io, etc.), OR
      - a YouTube search URL for videos, OR
      - a Google search URL for everything else.

    Every subtopic gets exactly 4 resources:
        1. One-shot video search
        2. Playlist search
        3. Complete-tutorial video search
        4. Documentation search (or a curated safe-domain URL if the LLM
           produced one)

    Plus up to 2 more curated docs if the LLM produced safe URLs.
    """

    weeks = payload.get("weeks")
    if not isinstance(weeks, list):
        return payload

    for week in weeks:
        for day in week.get("days", []) or []:
            for sub in day.get("subtopics", []) or []:

                title = str(sub.get("title", "")).strip()
                week_title = str(week.get("week_title", "")).strip()
                combined = title or week_title or subject

                new_resources = [
                    {
                        "title": f"One-shot video: {combined}",
                        "type": "video",
                        "url": _video_search(combined, "one shot"),
                        "purpose": (
                            f"A single video covering {combined} end-to-end."
                        ),
                        "is_search": True,
                    },
                    {
                        "title": f"Playlist: {combined}",
                        "type": "video",
                        "url": _video_search(combined, "playlist"),
                        "purpose": (
                            f"A curated playlist of tutorials on {combined}."
                        ),
                        "is_search": True,
                    },
                    {
                        "title": f"Complete tutorial: {combined}",
                        "type": "video",
                        "url": _video_search(combined, "complete tutorial"),
                        "purpose": (
                            f"The most relevant full tutorial on {combined}."
                        ),
                        "is_search": True,
                    },
                    {
                        "title": f"Documentation: {combined}",
                        "type": "documentation",
                        "url": _doc_search(combined),
                        "purpose": (
                            f"Official docs and references for {combined}."
                        ),
                        "is_search": True,
                    },
                ]

                # Preserve up to 2 curated docs the LLM happened to produce
                existing = sub.get("resources") or []
                kept = 0

                for r in existing:
                    if not isinstance(r, dict):
                        continue
                    url = r.get("url", "")
                    rtype = str(r.get("type", "")).lower()

                    if (
                        rtype in ("documentation", "article", "course")
                        and _is_safe_doc(url)
                        and kept < 2
                    ):
                        new_resources.append(
                            {
                                "title": r.get("title", "Reference"),
                                "type": r.get("type", "documentation"),
                                "url": url,
                                "purpose": r.get("purpose", ""),
                                "is_search": False,
                            }
                        )
                        kept += 1

                sub["resources"] = new_resources

    return payload


# =====================================================================
# Title / phrasing cleanup helpers
# =====================================================================

def _clean_week_title(
    raw: str,
    week_number: int,
    week_topics: list[str] | None = None,
    subject: str = "",
) -> str:
    import re
    s = raw.strip()
    patterns = [
        rf"^week\s*{week_number}\s*[:\-–—]\s*",
        r"^week\s*\d+\s*[:\-–—]\s*",
        r"^w\d+\s*[:\-–—]\s*",
    ]
    for pat in patterns:
        s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()

    generic_words = {
        "foundations", "foundation", "prerequisites", "prerequisite",
        "core", "basics", "basic", "introduction", "intro",
        "general", "week", "learning week", ""
    }
    subject_cleaned = re.sub(r"[^a-zA-Z0-9\s]", "", subject).strip().lower()
    lower_s = s.lower()
    is_generic = (
        lower_s in generic_words
        or lower_s == f"{subject_cleaned} foundations"
        or lower_s == f"{subject_cleaned} foundation"
        or lower_s == f"{subject_cleaned} core"
        or lower_s == f"{subject_cleaned} basics"
    )

    if is_generic:
        if week_topics and len(week_topics) > 0:
            first = week_topics[0].strip()
            first = re.sub(
                r"^(learn|understand|master|study|intro to|introduction to)\s+",
                "", first, flags=re.IGNORECASE
            ).strip()
            if len(week_topics) > 1:
                second = week_topics[1].strip()
                second = re.sub(
                    r"^(learn|understand|master|study|intro to|introduction to)\s+",
                    "", second, flags=re.IGNORECASE
                ).strip()
                s = f"{first} & {second}"
            else:
                s = f"{first} & Core Concepts"
        elif subject:
            s = f"{subject} Core Concepts"
        else:
            s = f"Week {week_number} Core Concepts"

    return s or f"Week {week_number}"


def _clean_starting_point(raw: str) -> str:
    s = raw.strip().rstrip(".")
    if not s:
        return ""
    words = s.split()
    if len(words) > 8:
        s = " ".join(words[:6])
    return s


# =====================================================================
# Stage 1 — outline
# =====================================================================

def _call_outline(client, profile, knowledge_state, weeks_needed: int):

    prompt = _outline_prompt(profile, knowledge_state, weeks_needed, client=client)

    response = requests.post(
        f"{client.base_url}/api/generate",
        json={
            "model": client.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        },
        timeout=client.timeout,
    )
    response.raise_for_status()

    raw_text = response.json().get("response", "")
    payload = json.loads(client._extract_json(raw_text))

    if not isinstance(payload, dict):
        raise ValueError("Outline response is not a JSON object")

    return payload


def _outline_prompt(profile, knowledge_state, weeks_needed: int, client=None) -> str:

    prior_list = (
        ", ".join(profile.prior_knowledge)
        if profile.prior_knowledge
        else "none stated"
    )
    total_hours = profile.study_hours_per_day * profile.duration_days

    if knowledge_state:
        knowledge_lines = "\n".join(
            f"- {skill}: {round(score * 100)}% mastery"
            for skill, score in sorted(
                knowledge_state.items(),
                key=lambda kv: kv[1],
            )
        )
        knowledge_block = (
            "DIAGNOSTIC MASTERY (measured, authoritative):\n"
            f"{knowledge_lines}"
        )
    else:
        knowledge_block = (
            "DIAGNOSTIC MASTERY: not measured. Rely on stated prior "
            "knowledge; assume Unknown for anything not stated."
        )

    family = "general"
    if client and hasattr(client, "_detect_subject_family"):
        family = client._detect_subject_family(profile.subject)
    else:
        s = profile.subject.lower()
        if any(kw in s for kw in ["machine learning", "neural", "deep learning"]) or s in {"ml", "ai"}:
            family = "machine_learning"
        elif "java" in s or "spring" in s:
            family = "java_backend"
        elif any(kw in s for kw in ["html", "css", "react", "web", "frontend", "javascript"]):
            family = "web_dev"
        elif "data science" in s or "pandas" in s:
            family = "data_science"
        elif "python" in s or "coding" in s or "programming" in s:
            family = "programming"

    if family == "machine_learning":
        pedagogical_blueprint = """
MANDATORY PEDAGOGICAL SEQUENCING (MACHINE LEARNING):
- Week 1 MUST be Python Programming & Core Syntax (Variables, conditionals, loops, functions, lists, dictionaries). NEVER begin with abstract math, linear algebra, calculus, or ML algorithms before programming foundations!
- Week 2 MUST be Numerical Computing with NumPy & Data Wrangling with Pandas (arrays, vectorization, DataFrames, indexing, data cleaning).
- Week 3 MUST be Applied Mathematics & Statistics for ML (vectors, matrices, dot products, basic probability, distributions, summary statistics).
- Week 4 MUST be Core Supervised Machine Learning Algorithms (linear regression, logistic regression, decision trees, train/test split, overfitting/underfitting, evaluation metrics).
- Week 5+ (if duration permits): Unsupervised Learning (clustering, PCA), Model Evaluation & End-to-End Capstone Project.
"""
    elif family == "java_backend":
        pedagogical_blueprint = """
MANDATORY PEDAGOGICAL SEQUENCING (JAVA & BACKEND):
- Week 1 MUST be Java Syntax & Object-Oriented Programming (Classes, Objects, Methods, Encapsulation, Inheritance, Polymorphism).
- Week 2 MUST be Java Collections Framework (List, Set, Map), Exception Handling & File I/O.
- Week 3 MUST be Relational Databases, SQL Queries, JDBC & Build Tools (Maven/Gradle).
- Week 4 MUST be Spring Framework Core & Spring Boot (Dependency Injection, REST Controllers, Request Mapping).
- Week 5+ (if duration permits): Spring Data JPA/Hibernate & End-to-End RESTful API Project.
"""
    elif family == "web_dev":
        pedagogical_blueprint = """
MANDATORY PEDAGOGICAL SEQUENCING (WEB DEVELOPMENT):
- Week 1 MUST be HTML5 Semantic Structure & Modern CSS3 Styling (Flexbox, Grid Layouts, Responsive Design).
- Week 2 MUST be JavaScript Fundamentals & DOM Manipulation (Variables, Functions, Event Listeners, Dynamic DOM Updates).
- Week 3 MUST be Asynchronous JavaScript & REST APIs (Promises, async/await, Fetch API, JSON Handling).
- Week 4 MUST be Frontend Frameworks (React/Vue Components, State, Props) & Modern Build Tools.
- Week 5+ (if duration permits): Full-Stack Integration, State Management, and Capstone Web Application.
"""
    elif family == "data_science":
        pedagogical_blueprint = """
MANDATORY PEDAGOGICAL SEQUENCING (DATA SCIENCE):
- Week 1 MUST be Python for Data Analysis & Core Syntax (Data types, loops, functions, lists/dicts).
- Week 2 MUST be Data Wrangling with Pandas & NumPy (DataFrames, cleaning missing data, filtering, group by).
- Week 3 MUST be SQL for Data Analysis (SELECT, WHERE, JOINs, Grouping, Aggregations).
- Week 4 MUST be Exploratory Data Analysis (EDA) & Data Visualization (Matplotlib, Seaborn).
- Week 5+ (if duration permits): Applied Statistics, Hypothesis Testing, and Predictive Analytics Project.
"""
    elif family == "programming":
        pedagogical_blueprint = """
MANDATORY PEDAGOGICAL SEQUENCING (PROGRAMMING):
- Week 1 MUST be Programming Fundamentals & Syntax (Variables, data types, input/output, conditional logic).
- Week 2 MUST be Loops, Functions & Modular Code (for/while loops, function definitions, parameters, return values).
- Week 3 MUST be Fundamental Data Structures (Arrays/Lists, Dictionaries/Maps, Strings).
- Week 4 MUST be Object-Oriented Programming or Algorithmic Problem Solving.
- Week 5+ (if duration permits): Practical Application Development & Capstone Project.
"""
    else:
        pedagogical_blueprint = """
MANDATORY PEDAGOGICAL SEQUENCING:
- Week 1 MUST establish practical hands-on syntax and core tools before theoretical concepts.
- Advance logically from foundational tools to core techniques, then advanced topics, culminating in a practical project.
"""

    return f"""
You are designing the WEEK-LEVEL OUTLINE of a learning roadmap.

Learner:
    Subject:        {profile.subject}
    Current level:  {profile.current_level}
    Target level:   {profile.target_level}
    Duration:       {profile.duration_days} days
    Daily time:     {profile.study_hours_per_day} hours/day
    Total budget:   {total_hours} hours
    Stated prior:   {prior_list}

{knowledge_block}

{pedagogical_blueprint}

IMPORTANT RULES
---------------
- Sequence topics according to the pedagogical blueprint above.
- Produce EXACTLY {weeks_needed} weeks. No more, no fewer.
- week_title MUST be a descriptive, topic-specific title naming the actual technologies and concepts covered in that week.
  Examples: "Python Basics & Core Programming", "Data Wrangling with NumPy & Pandas", "Applied Mathematics & Statistics for ML", "Supervised Learning Algorithms".
- DO NOT use generic single-word titles like "Foundations", "Prerequisites", "Core", "Basics", "Introduction", or "General".
- DO NOT prefix with "Week 1:" or "Week 1 - " (the frontend automatically adds its own week number).

TASK
----
For each of the {weeks_needed} weeks, produce:
    week_number        1..{weeks_needed}
    week_title         Topic-specific descriptive title (NO "Week 1:" prefix, NO generic "Foundations")
    phase              one of: Foundations, Prerequisites, Core,
                       Intermediate, Application, Project
    goal               one sentence
    topics             EXACTLY {TOPICS_PER_WEEK} short topic names
                       (single line each, no details)

For learner_analysis.starting_point, use a SHORT PHRASE (2-4 words),
not a full sentence. Examples: "Java basics", "Python syntax",
"Statistics fundamentals".

This is an OUTLINE ONLY. Do NOT include descriptions, resources,
objectives, or per-day detail.

Return ONLY valid JSON:

{{
  "learner_analysis": {{
    "starting_point": "short phrase, not a sentence",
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
      "week_title": "Python Basics & Core Syntax",
      "phase": "Foundations",
      "goal": "Master core syntax, data types, control flow, and functions.",
      "topics": ["Python variables & data types", "Conditionals and boolean logic", "Loops and iterations", "Functions and scope"]
    }}
  ]
}}

Rules:
- The weeks array MUST contain exactly {weeks_needed} entries.
- Every week MUST list EXACTLY {TOPICS_PER_WEEK} topics.
- No markdown.
"""


# =====================================================================
# Stage 2 — batched per-topic resources
# =====================================================================

def _call_topic_batch_safe(client, profile, batch):
    try:
        return _call_topic_batch(client, profile, batch)
    except Exception:
        return None


def _call_topic_batch(client, profile, batch) -> list[dict]:

    prompt = _topic_batch_prompt(profile, batch)

    response = requests.post(
        f"{client.base_url}/api/generate",
        json={
            "model": client.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        },
        timeout=client.timeout,
    )
    response.raise_for_status()

    raw_text = response.json().get("response", "")
    payload = json.loads(client._extract_json(raw_text))

    if not isinstance(payload, dict):
        raise ValueError("Batch response is not a JSON object")

    items = payload.get("topics", [])
    if not isinstance(items, list):
        items = []

    out = []
    for idx, item in enumerate(batch):
        if idx < len(items) and isinstance(items[idx], dict):
            out.append(items[idx])
        else:
            out.append(_topic_stub(profile, item["topic"]))

    return out


def _topic_batch_prompt(profile, batch) -> str:

    lines = []
    for idx, item in enumerate(batch, 1):
        week = item["week"]
        topic = item["topic"]
        lines.append(
            f"  {idx}. topic=\"{topic}\"  (week=\"{week['week_title']}\", "
            f"phase=\"{week['phase']}\")"
        )
    topics_block = "\n".join(lines)

    return f"""
You are providing the DETAILS for a batch of topics in a learning roadmap.

Learner context:
    Subject:       {profile.subject}
    Current level: {profile.current_level}
    Target level:  {profile.target_level}

Topics to describe (in this exact order):
{topics_block}

TASK
----
For EACH topic above, produce:
  1. description         — 1-2 sentences
  2. learning_objectives — 2-3 concrete objectives
  3. practice_task       — ONE short actionable task

You do NOT need to provide URLs. The application will attach
guaranteed-valid resources automatically.

Return ONLY valid JSON with a "topics" array aligned to the input order:

{{
  "topics": [
    {{
      "topic": "<must match the input topic name exactly>",
      "description": "...",
      "learning_objectives": ["...", "..."],
      "practice_task": "..."
    }}
  ]
}}

Rules:
- The "topics" array MUST contain EXACTLY {len(batch)} entries.
- Each entry's "topic" MUST exactly match the corresponding input name.
- No markdown.
- No URLs, no resources, no code fences.
"""


def _topic_stub(profile, topic: str) -> dict:

    return {
        "topic": topic,
        "description": f"Study {topic} step by step.",
        "learning_objectives": [
            f"Explain {topic}.",
            f"Apply {topic} in a small exercise.",
        ],
        "practice_task": f"Complete one exercise related to {topic}.",
    }


# =====================================================================
# Assembly — Python only
# =====================================================================

def _assemble_weeks(weeks_spec: list, topic_details: dict) -> list:

    out = []

    for week in weeks_spec:

        days = []
        topics = week["topics"]

        if not topics:
            topics = [week["week_title"]]

        day_count = week["day_count"]
        start_day = week["start_day"]

        for i in range(day_count):

            day_number = start_day + i
            topic = topics[i % len(topics)]

            key = f"w{week['week_number']}::{topic}"
            detail = topic_details.get(key) or _topic_stub(
                {"subject": "the subject"}, topic
            )

            subtopic_id = f"week{week['week_number']}_day{day_number}_subtopic1"

            subtopic = {
                "subtopic_id": subtopic_id,
                "title": topic,
                "description": str(detail.get("description", "")).strip(),
                "estimated_hours": 2.0,
                "learning_objectives": [
                    str(o).strip()
                    for o in detail.get("learning_objectives", [])
                    if str(o).strip()
                ],
                "resources": [],
                "practice_tasks": [
                    str(detail.get("practice_task", "")).strip()
                ] if detail.get("practice_task") else [],
            }

            days.append(
                {
                    "day_number": day_number,
                    "title": topic,
                    "goal": str(detail.get("description", "")).strip()
                    or f"Study {topic}.",
                    "subtopics": [subtopic],
                    "checkpoint": (
                        f"Checkpoint: explain {topic} and complete the "
                        "practice task."
                    ),
                }
            )

        out.append(
            {
                "week_number": week["week_number"],
                "week_title": week["week_title"],
                "phase": week["phase"],
                "goal": week["goal"],
                "difficulty": 2,
                "prerequisites": [],
                "dependency_weeks": [],
                "learning_objectives": [f"Understand {week['week_title']}."],
                "days": days,
            }
        )

    return out


# =====================================================================
# Helpers
# =====================================================================

def _compute_day_distribution(
    duration_days: int,
    weeks_needed: int,
) -> list[int]:

    base = duration_days // weeks_needed
    remainder = duration_days % weeks_needed

    distribution = [base] * weeks_needed
    for i in range(remainder):
        distribution[i] += 1

    return distribution


def _default_phase(index: int, total: int) -> str:

    if total <= 1:
        return "Core"

    ratio = index / max(1, total - 1)

    if ratio < 0.15:
        return "Foundations"
    if ratio < 0.4:
        return "Prerequisites"
    if ratio < 0.7:
        return "Core"
    if ratio < 0.9:
        return "Application"

    return "Project"


# =====================================================================
# Safety nets
# =====================================================================

def _renumber_whole_curriculum(payload: dict, duration_days: int) -> dict:

    weeks = payload.get("weeks")
    if not isinstance(weeks, list):
        return payload

    all_days = []
    for week in weeks:
        for day in week.get("days", []) or []:
            all_days.append(day)

    def _key(d):
        try:
            return int(d.get("day_number", 0))
        except Exception:
            return 0

    all_days.sort(key=_key)

    if len(all_days) > duration_days:
        all_days = all_days[:duration_days]

    while len(all_days) < duration_days and all_days:
        all_days.append(dict(all_days[-1]))

    for i, day in enumerate(all_days):
        day["day_number"] = i + 1

    idx = 0
    for week in weeks:
        days_for_this_week = week.get("days", []) or []
        n = len(days_for_this_week)
        week["days"] = all_days[idx : idx + n]
        idx += n

    if idx < len(all_days) and weeks:
        weeks[-1]["days"].extend(all_days[idx:])

    return payload


def _dedupe_resource_urls(payload: dict) -> dict:

    from collections import Counter

    weeks = payload.get("weeks")
    if not isinstance(weeks, list):
        return payload

    url_counts = Counter()

    for week in weeks:
        for day in week.get("days", []) or []:
            for sub in day.get("subtopics", []) or []:
                for r in sub.get("resources", []) or []:
                    url = r.get("url")
                    if isinstance(url, str):
                        url_counts[url] += 1

    kept_counts = Counter()
    MAX_KEEP = 2

    for week in weeks:
        for day in week.get("days", []) or []:
            for sub in day.get("subtopics", []) or []:

                sub_title = str(sub.get("title", "")).strip() or "topic"

                for r in sub.get("resources", []) or []:

                    url = r.get("url")
                    if not isinstance(url, str):
                        continue

                    if url_counts[url] <= MAX_KEEP:
                        continue

                    kept_counts[url] += 1

                    if kept_counts[url] > MAX_KEEP:
                        # Replace with a fresh per-subtopic search URL
                        rtype = str(r.get("type", "website")).lower()
                        if "video" in rtype:
                            r["url"] = _video_search(sub_title, "tutorial")
                        else:
                            r["url"] = _doc_search(sub_title)
                        r["is_search"] = True

    return payload