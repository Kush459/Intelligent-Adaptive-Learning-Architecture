# IALA — Intelligent Adaptive Learning Architecture

## 1. What is This Project?
**IALA (Intelligent Adaptive Learning Architecture)** is a web application that generates personalized, multi-week learning roadmaps using a local LLM (Ollama) and pairs them with a **deterministic probability and optimization engine** to allocate study time, classify risk, track learner mastery via quizzes, and adapt roadmaps over time.

### Core Architectural Principle
* **LLM (`iala/llm/`)** is strictly responsible for generating curriculum content, diagnostic questions, and quiz questions (with deterministic fallbacks when Ollama is unavailable).
* **Probability Engine (`iala/probability_engine/`)** performs all mathematical calculations deterministically (conditional success, risk classification, binomial quiz evidence, Bayesian mastery updates, and expected value comparisons). All values are explicitly labeled as *model-estimated probabilities*.
* **Roadmap Optimizer (`iala/roadmap/`)** uses those probabilities and the learner's available hours to allocate study time, drop optional topics under capacity constraints, and recommend a schedule (`Balanced`, `Fast`, or `Practice-heavy`).

---

## 2. Tech Stack
* **Backend:** Python 3, Flask (`>=3.0,<4.0`), Werkzeug Security (password hashing & sessions)
* **Database:** MySQL 9.5 (`PyMySQL >=1.1,<2.0` + `cryptography` via `iala/database.py`, `utf8mb4_unicode_ci`, InnoDB)
* **Environment Config:** `python-dotenv >=1.0,<2.0` (loads `.env` or `cred.env`)
* **Local LLM Integration:** Ollama REST API (`requests >=2.31,<3.0`, default model `qwen2.5:3b` in `iala/config.py`)
* **PDF Generation:** ReportLab (`reportlab >=4.0,<5.0` in `iala/pdf_export.py`)
* **Frontend:** Jinja2 HTML templates with inline CSS & Vanilla JavaScript (`templates/dashboard.html`, `templates/login.html`, `templates/register.html`)
* **Testing:** `pytest` (`>=8.0,<9.0`) & Python `unittest` (`tests/`)

---

## 3. What We Are Trying to Achieve (In Progress / Not Achieved Yet)
We have completed a production-readiness audit of the codebase, **but none of the fixes below have been implemented yet**. Here is what we are trying to achieve and what is currently missing:

1. **Test Suite Repair (Mostly Done — `19/19` Passing)**
   * *Done:* Added `reportlab`, `PyMySQL`, `cryptography`, and `python-dotenv` to `requirements.txt`, fixed both failing tests in `tests/test_workflow.py` (plus the `study_hours_per_day=0` bug in `app.py`), and removed the old `iala.db` backup.
   * *Remaining gap:* `test_curriculum_and_diagnostic.py` and `test_quiz_generation.py` still read seeded MySQL rows (`user_id=3`, `roadmap_id=69`).
   * *Goal:* Seed and clean up all test data per run so tests never depend on pre-existing rows.
2. **Security & Session Hardening (Not Done Yet)**
   * *Current gap:* Full quiz payloads (including correct answers) and seen-question lists live in client-side cookies, `IALA_SECRET_KEY` has a hardcoded fallback, `app.py` runs with `debug=True`, and there is no CSRF protection or rate limiting.
   * *Goal:* Store quiz sessions server-side, require `IALA_SECRET_KEY` in production, disable debug mode by default, add CSRF & rate limiting, and configure a WSGI server (`gunicorn`).
3. **Concurrency & Multi-Worker Safety (Partially Done — Migrated to MySQL)**
   * *Done:* Replaced SQLite with MySQL 9.5 (InnoDB, foreign keys, `utf8mb4_unicode_ci`) and migrated all 8 tables (395 rows).
   * *Remaining gap:* Background roadmap generation `JOBS` still live in an in-memory Python dict without `user_id` ownership checks.
   * *Goal:* Persist jobs in MySQL with `user_id` ownership enforcement so multiple workers operate safely.
4. **Observability & Correctness (Not Done Yet)**
   * *Current gap:* Silent `except Exception: pass` blocks swallow failures (e.g., Bayesian sync in `module_quiz_grade`), and module quizzes only update the first matching topic instead of all topics in the 2-week module.
   * *Goal:* Replace silent exception swallowing with structured logging and explicit error handling, and sync Bayesian mastery across all topics covered by a module quiz.
5. **Maintainability & Docs Alignment (Not Done Yet)**
   * *Current gap:* `app.py` (1,532 lines), `ollama.py` (1,776 lines), `incremental.py` (1,032 lines), and `dashboard.html` (3,892 lines) are monolithic; `docs/*.md` are 3-line stubs; `README.md` references a missing `.env.example` and `llama3.2` instead of `qwen2.5:3b`.
   * *Goal:* Modularize routes into Flask Blueprints, extract fallback banks and frontend assets, add `.env.example`, and bring `docs/` and `README.md` up to date.

---

## 4. What's Been Already Built
* **Authentication & Learner Profiles (`app.py`, `iala/models.py`, `iala/database.py`):**
  * User registration, login, logout, and session-based auth.
  * `LearnerProfile` capture (`subject`, `current_level`, `target_level`, `study_hours_per_day`, `duration_days`, `prior_knowledge`).
* **Prerequisite Diagnostic (`app.py`, `iala/llm/ollama.py`):**
  * 10-question diagnostic generator and grader (`/api/diagnostic/generate`, `/api/diagnostic/grade`, `/api/diagnostic/reset`) to seed initial `knowledge_state`.
* **Two-Stage Incremental Curriculum Generator (`iala/llm/incremental.py`, `iala/llm/ollama.py`):**
  * Week-level outline generation followed by parallel batched topic detail generation (`LearningWeek` → `LearningDay` → `Subtopic` → `Resource` + `practice_tasks` + `checkpoint`).
  * Safe URL normalization for YouTube/Google search and curated documentation domains, plus deterministic subject-aware fallbacks.
  * Asynchronous job startup & polling (`/api/roadmaps/start`, `/api/roadmaps/progress/<job_id>`, `/api/roadmaps/result/<job_id>`).
* **Probability Engine & Roadmap Optimizer (`iala/probability_engine/service.py`, `iala/roadmap/optimizer.py`):**
  * Conditional success probability, risk levels (`Low`, `Moderate`, `High`, `Very High`), weighted hour allocation, optional-topic pruning, and 3-plan expected value comparison.
* **Module To-Dos & Adaptive Quizzes (`iala/services.py`, `app.py`):**
  * Auto-generated 2-week module to-dos + custom user to-dos (`/api/roadmaps/<id>/todos`).
  * Module quizzes (`/api/roadmaps/<id>/module-quiz/*`), Final Module Test unlocked at ≥75% average (`/api/roadmaps/<id>/final-quiz/*`), and standalone/legacy topic quizzes.
  * Bayesian mastery updates (`topic_mastery`, `quiz_attempts`) and roadmap regeneration (`/api/roadmaps/<id>/regenerate`) with `adaptation_notice`.
* **Insights Dashboard & PDF Export (`app.py`, `templates/dashboard.html`, `iala/pdf_export.py`):**
  * `/api/roadmaps/<id>/insights` exposing binomial PMF, Bayes prior/posterior trajectory, topic factors, and schedule plan comparisons.
  * Full roadmap PDF download via `/api/roadmaps/<id>/pdf`.

---

## 5. Changelog
> All feature additions, removals, and fixes are grouped by date with timestamps (`Asia/Kolkata`, UTC+05:30).

### 2026-12-30
* **21:22 IST** — Installed `requirements.txt` (`PyMySQL`, `cryptography`, `python-dotenv`, `reportlab`) into the Framework Python 3.13 interpreter (`/Library/Frameworks/Python.framework/Versions/3.13/bin/python3`) to resolve `ModuleNotFoundError: No module named 'pymysql'` during `app.py` auto-reload, and verified `create_app()` connects to MySQL (`iala`) on both Framework and Anaconda Python.
* **21:14 IST** — Created `database/schema.sql` containing the complete MySQL 9.5+ schema (all 8 tables, indexes, and foreign keys), deleted the old `iala.db` backup, fixed the 2 failing tests in `tests/test_workflow.py` (updated to `_validate_curriculum`, mocked `generate_incremental`, verified subtopic resources), and fixed a falsy `0` bug in `app.py` (`/api/roadmaps` and `/api/roadmaps/start`) where `study_hours_per_day=0` was overwritten with `2`. Full suite now passes (`19 passed`).
* **21:08 IST** — Migrated entire project database from SQLite (`iala.db`) to **MySQL 9.5 only** (`iala` database, `iala_user@127.0.0.1`), converted `iala/database.py` and `iala/config.py` to `PyMySQL`, moved raw SQL queries out of `app.py` and `iala/services.py` into `Database` methods, added `scripts/migrate_sqlite_to_mysql.py`, `.env.example`, and updated `requirements.txt` (`PyMySQL`, `cryptography`, `python-dotenv`, `reportlab`). Verified 100% matching row counts across all 8 tables (395 rows) and smoke-tested all core Flask routes (`200 OK`).
* **20:54 IST** — Connected local project to GitHub (`https://github.com/Kush459/Intelligent-Adaptive-Learning-Architecture.git`, SHA-256 object format), verified `.gitignore` excludes `cred.env`, `*.env`, and `iala.db`, and pushed initial codebase commit to `main`.
* **20:29 IST** — Cleaned up `.DS_Store`, `__pycache__/`, `.pytest_cache/`, and redundant `fix_summary.md`; added `.gitignore` to exclude OS metadata, caches, virtualenvs, `.env`, and runtime `*.db` files.
* **20:27 IST** — Updated `iala.md` Section 3 to clearly mark all production-hardening items as **not achieved yet** (describing current gaps vs. target state).
* **20:24 IST** — Created `iala.md` to document the project overview, tech stack, pending production-hardening goals, existing features, and timestamped changelog.
* **19:59 IST** — Audited the codebase (`app.py`, `iala/`, `templates/`, `tests/`, `requirements.txt`, `docs/`) and identified production/security/test issues (no code fixes applied yet).
