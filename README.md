# Intelligent Adaptive Learning Architecture (IALA)

IALA generates a structured learning roadmap with a local Ollama model, then uses a separate deterministic probability engine to allocate time, classify risk, compare schedules, and adapt after quizzes. It deliberately labels its values as **model-estimated probabilities**, not real-world empirical success rates.

## Architecture

`Profile → Ollama JSON → validation → probability analysis → optimized roadmap → quiz → binomial evidence → Bayes update → adapted roadmap`

The Flask application lives in `app.py`. Core code is in `iala/`: `llm/` only obtains topic content; `probability_engine/` contains all mathematical logic; `roadmap/` makes schedule/adaptation decisions; `database.py` persists goals, roadmaps, mastery, attempts, and adaptations in SQLite.

## Mathematics and decisions

- Conditional success: `0.35*time coverage + 0.25*difficulty ease + 0.20*prerequisite readiness + 0.10*level fit + 0.10*prior performance`. This changes topic risk and time allocation.
- Difficulty (0–1): 45% LLM difficulty, 15% prerequisite count, 20% study hours, 10% learner mismatch, 10% dependency depth.
- Bayes: quiz accuracy defines explicit `P(evidence|mastery)` and `P(evidence|not mastery)` likelihoods, then updates stored topic mastery. The posterior re-optimizes the roadmap.
- Binomial: quiz feedback exposes exact/at-least/pass probabilities and expected correct answers using `C(n,k)p^k(1-p)^(n-k)`; the score feeds the Bayes update.
- Expected value: Balanced, Fast, and Practice-heavy plans calculate `Σ outcome × probability`; the highest expected outcome is recommended.
- Allocation: available hours are apportioned by `estimated hours × (1 + risk)`. Optional material is omitted when capacity is insufficient. Risk thresholds are environment-configurable.

## Run

1. Install: `python3 -m pip install -r requirements.txt`
2. Start Ollama (optional fallback works without it): `ollama serve`, then `ollama pull llama3.2`.
3. Copy `.env.example` values into your environment as desired.
4. Run: `python3 app.py`, then visit `http://127.0.0.1:5000`.
5. Test: `python3 -m unittest discover -s tests -v`.

## API

- `GET /api/health` — app/Ollama status.
- `POST /api/roadmaps` — profile JSON (`subject`, `current_level`, `target_level`, `study_hours_per_day`, `duration_days`, optional `preferences`, `prior_knowledge`).
- `GET /api/roadmaps/{id}` — persisted state.
- `POST /api/roadmaps/{id}/quiz` — `{topic_id, score, total, pass_mark?}`; evaluates binomial evidence, performs Bayes, and adapts the plan.

See `docs/` for architecture, assumptions, persistence, formula, adaptation, and API detail.
