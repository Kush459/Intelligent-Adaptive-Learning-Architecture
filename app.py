"""Standalone IALA Flask application."""

import os
import threading
import time
import uuid

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
    send_file,
)

from werkzeug.security import (
    check_password_hash,
    generate_password_hash,
)

from iala.config import settings
from iala.database import Database
from iala.llm import OllamaRoadmapClient
from iala.models import LearnerProfile
from iala.probability_engine import ProbabilityService
from iala.services import IALAService
from iala.pdf_export import build_roadmap_pdf


JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
JOB_TTL_SECONDS = 600


def _cleanup_old_jobs():
    now = time.time()
    with JOBS_LOCK:
        expired = [
            jid for jid, job in JOBS.items()
            if now - job.get("created_at", 0) > JOB_TTL_SECONDS
        ]
        for jid in expired:
            JOBS.pop(jid, None)


def _new_job() -> str:
    jid = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[jid] = {
            "status": "running",
            "percent": 0,
            "message": "Starting...",
            "roadmap": None,
            "error": None,
            "created_at": time.time(),
        }
    return jid


def _update_job(job_id, percent=None, message=None, status=None, roadmap=None, error=None):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        if percent is not None: job["percent"] = percent
        if message is not None: job["message"] = message
        if status is not None: job["status"] = status
        if roadmap is not None: job["roadmap"] = roadmap
        if error is not None: job["error"] = error


def create_app(test_config=None):
    app = Flask(__name__)

    app.secret_key = (
        (test_config or {}).get(
            "secret_key",
            os.getenv("IALA_SECRET_KEY", "change-this-development-key"),
        )
    )

    config = (
        settings
        if not test_config
        else type("Config", (), {**settings.__dict__, **test_config})()
    )

    db = Database(
        host=config.mysql_host,
        port=config.mysql_port,
        user=config.mysql_user,
        password=config.mysql_password,
        database=config.mysql_database,
    )
    db.initialize()

    llm = OllamaRoadmapClient(
        config.ollama_base_url,
        config.ollama_model,
        config.ollama_timeout_seconds,
    )

    probability = ProbabilityService(config.risk_thresholds)
    service = IALAService(db, llm, probability)
    app.extensions["iala_service"] = service

    # ===============================================================
    # AUTH
    # ===============================================================

    @app.route("/", methods=["GET", "POST"])
    def register():
        if session.get("user_id"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")

            if len(name) < 2 or "@" not in email or len(password) < 8:
                flash("Enter a name, valid email, and a password of at least 8 characters.", "error")
            elif not db.create_user(name, email, generate_password_hash(password)):
                flash("An account with that email already exists.", "error")
            else:
                user = db.get_user_by_email(email)
                session["user_id"] = user["id"]
                session["user_name"] = user["name"]
                return redirect(url_for("dashboard"))

        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            user = db.get_user_by_email(
                request.form.get("email", "").strip().lower()
            )
            if user and check_password_hash(
                user["password_hash"], request.form.get("password", ""),
            ):
                session["user_id"] = user["id"]
                session["user_name"] = user["name"]
                return redirect(url_for("dashboard"))
            flash("Incorrect email or password.", "error")
        return render_template("login.html")

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.get("/roadmap")
    def dashboard():
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return render_template("dashboard.html", user_name=session["user_name"])

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "ollama_connected": service.llm.check_connection(),
            "model": config.ollama_model,
        })

    # ===============================================================
    # DIAGNOSTIC
    # ===============================================================

    @app.post("/api/diagnostic/generate")
    def diagnostic_generate():
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        try:
            data = request.get_json(force=True) or {}
        except Exception:
            return jsonify({"error": "invalid JSON body"}), 400

        subject = str(data.get("subject", "")).strip()
        if not subject:
            return jsonify({"error": "subject is required"}), 400

        try:
            questions = service.llm.generate_prerequisite_questions(subject, count=10)
        except Exception as error:
            return jsonify({"error": str(error)}), 500

        session["diagnostic"] = {
            "subject": subject,
            "duration_days": int(data.get("duration_days", 30)),
            "study_hours_per_day": float(data.get("study_hours_per_day", 2)),
            "prior_knowledge": [
                str(i).strip() for i in data.get("prior_knowledge", []) if str(i).strip()
            ],
            "questions": questions,
        }

        return jsonify({
            "subject": subject,
            "questions": [
                {"id": q["id"], "topic": q["topic"], "question": q["question"], "options": q["options"]}
                for q in questions
            ],
        }), 200

    @app.post("/api/diagnostic/grade")
    def diagnostic_grade():
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        diag = session.get("diagnostic", {})
        if not diag.get("questions"):
            return jsonify({"error": "no active diagnostic session"}), 400

        try:
            answers = request.get_json(force=True).get("answers", [])
        except Exception:
            return jsonify({"error": "invalid JSON body"}), 400

        questions = diag["questions"]
        if len(answers) != len(questions):
            return jsonify({"error": f"expected {len(questions)} answers"}), 400

        topic_correct = {}
        topic_total = {}
        correct_count = 0

        for q, raw_answer in zip(questions, answers):
            topic = q.get("topic", "Foundations")
            topic_total[topic] = topic_total.get(topic, 0) + 1
            try:
                ans = int(raw_answer)
            except (TypeError, ValueError):
                ans = -1
            if ans == int(q.get("answer", -1)):
                topic_correct[topic] = topic_correct.get(topic, 0) + 1
                correct_count += 1

        mastery = {}
        for topic, total in topic_total.items():
            got = topic_correct.get(topic, 0)
            mastery[topic] = round(got / total, 3)

        overall = round(correct_count / len(questions), 3)
        session["knowledge_state"] = mastery
        session["diagnostic_overall"] = overall

        return jsonify({
            "mastery": mastery,
            "overall": overall,
            "correct": correct_count,
            "total": len(questions),
        }), 200

    @app.post("/api/diagnostic/reset")
    def diagnostic_reset():
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        session.pop("diagnostic", None)
        session.pop("knowledge_state", None)
        session.pop("diagnostic_overall", None)
        return jsonify({"reset": True}), 200

    # ===============================================================
    # CREATE ROADMAP
    # ===============================================================

    @app.post("/api/roadmaps")
    def roadmaps():
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        try:
            payload = request.get_json(force=True)
            diag = session.get("diagnostic", {})
            study_hours = payload.get("study_hours_per_day")
            if study_hours is None:
                study_hours = diag.get("study_hours_per_day")
            if study_hours is None:
                study_hours = 2
            duration_days = payload.get("duration_days")
            if duration_days is None:
                duration_days = diag.get("duration_days")
            if duration_days is None:
                duration_days = 30
            merged = {
                "subject": payload.get("subject") or diag.get("subject") or "Machine Learning",
                "current_level": payload.get("current_level", "beginner"),
                "target_level": payload.get("target_level", "intermediate"),
                "study_hours_per_day": study_hours,
                "duration_days": duration_days,
                "prior_knowledge": payload.get("prior_knowledge") or diag.get("prior_knowledge") or [],
            }

            profile = parse_profile(merged)
            if profile.prior_knowledge:
                profile.prior_performance = session.get("diagnostic_prior_performance", 0.5)

            knowledge_state = session.get("knowledge_state")

            roadmap = service.create_roadmap(
                profile,
                user_id=session["user_id"],
                knowledge_state=knowledge_state,
            )

            session.pop("diagnostic", None)
            session.pop("knowledge_state", None)
            session.pop("diagnostic_overall", None)

            session.pop("module_quiz_seen_questions", None)
            session.pop("final_quiz_seen_questions", None)

            return jsonify(roadmap), 201

        except (TypeError, KeyError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    @app.post("/api/roadmaps/start")
    def roadmaps_start():
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        try:
            payload = request.get_json(force=True)
            diag = session.get("diagnostic", {})
            study_hours = payload.get("study_hours_per_day")
            if study_hours is None:
                study_hours = diag.get("study_hours_per_day")
            if study_hours is None:
                study_hours = 2
            duration_days = payload.get("duration_days")
            if duration_days is None:
                duration_days = diag.get("duration_days")
            if duration_days is None:
                duration_days = 30
            merged = {
                "subject": payload.get("subject") or diag.get("subject") or "Machine Learning",
                "current_level": payload.get("current_level", "beginner"),
                "target_level": payload.get("target_level", "intermediate"),
                "study_hours_per_day": study_hours,
                "duration_days": duration_days,
                "prior_knowledge": payload.get("prior_knowledge") or diag.get("prior_knowledge") or [],
            }

            profile = parse_profile(merged)
            if profile.prior_knowledge:
                profile.prior_performance = session.get("diagnostic_prior_performance", 0.5)

            knowledge_state = session.get("knowledge_state")
            user_id = session["user_id"]

            _cleanup_old_jobs()
            job_id = _new_job()

            def worker():
                try:
                    def on_progress(pct, msg):
                        _update_job(job_id, percent=pct, message=msg)

                    roadmap = service.create_roadmap(
                        profile,
                        user_id=user_id,
                        knowledge_state=knowledge_state,
                        progress_callback=on_progress,
                    )
                    _update_job(job_id, status="done", percent=100, message="Ready!", roadmap=roadmap)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    _update_job(job_id, status="error", message="Generation failed", error=str(exc))

            threading.Thread(target=worker, daemon=True).start()
            return jsonify({"job_id": job_id}), 202

        except (TypeError, KeyError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    @app.get("/api/roadmaps/progress/<job_id>")
    def roadmaps_progress(job_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "job not found"}), 404
        return jsonify({
            "job_id": job_id,
            "status": job["status"],
            "percent": job["percent"],
            "message": job["message"],
            "error": job["error"],
        }), 200

    @app.get("/api/roadmaps/result/<job_id>")
    def roadmaps_result(job_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "job not found"}), 404
        if job["status"] == "running":
            return jsonify({"error": "job not finished"}), 409
        if job["status"] == "error":
            return jsonify({"error": job["error"] or "generation failed"}), 500

        roadmap = job["roadmap"]
        with JOBS_LOCK:
            JOBS.pop(job_id, None)

        session.pop("diagnostic", None)
        session.pop("knowledge_state", None)
        session.pop("diagnostic_overall", None)
        session.pop("module_quiz_seen_questions", None)
        session.pop("final_quiz_seen_questions", None)

        return jsonify(roadmap), 200

    # ===============================================================
    # GET LATEST / GET
    # ===============================================================

    @app.get("/api/roadmaps/latest")
    def get_latest_roadmap():
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        roadmap = service.get_latest_roadmap(user_id=session["user_id"])
        if not roadmap:
            return jsonify({"roadmap": None}), 200
        return jsonify({"roadmap": roadmap}), 200

    @app.get("/api/roadmaps/<int:roadmap_id>")
    def get_roadmap(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        roadmap = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        if not roadmap:
            return jsonify({"error": "roadmap not found"}), 404
        return jsonify(roadmap), 200

    # ===============================================================
    # INSIGHTS — plain-language math trail
    # ===============================================================

    @app.get("/api/roadmaps/<int:roadmap_id>/insights")
    def roadmap_insights(roadmap_id):
        """
        Return data for the Insights tab:
        - latest_quiz: most recent quiz with binomial PMF, Bayes
          intermediates, optimizer decision, and topic factor values.
        - plans: three schedule options with expected values.
        - recommended_plan: optimizer's chosen plan name.
        - factors_fallback: average factor values when no quiz yet.
        - trajectory: all quiz attempts (per topic) for the chart.
        """

        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        record = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        if not record:
            return jsonify({"error": "roadmap not found"}), 404

        probability = service.probability

        # ---------- Plans (always available) ----------
        optimized = record.get("optimized") or {}
        plans_raw = optimized.get("plans") or []
        plans = []
        for p in plans_raw:
            if not isinstance(p, dict):
                continue
            plans.append({
                "name": str(p.get("name", "Plan")),
                "estimated_hours": float(p.get("estimated_hours", 0) or 0),
                "completion_probability": float(p.get("completion_probability", 0) or 0),
                "expected_outcome": float(p.get("expected_outcome", 0) or 0),
                "risk": str(p.get("risk", "")),
            })

        recommended_plan = str(optimized.get("recommended_plan", ""))
        if plans and not recommended_plan:
            recommended_plan = max(
                plans, key=lambda p: p["expected_outcome"]
            )["name"]

        # ---------- Factor fallback (avg across topics) ----------
        factor_keys = [
            "time_coverage",
            "difficulty_ease",
            "prerequisite_readiness",
            "learner_level_fit",
            "previous_performance",
        ]
        factor_sums = {k: 0.0 for k in factor_keys}
        factor_count = 0

        for item in optimized.get("topics", []) or []:
            factors = item.get("factors") or {}
            if not isinstance(factors, dict):
                continue
            for k in factor_keys:
                try:
                    factor_sums[k] += float(factors.get(k, 0.0))
                except (TypeError, ValueError):
                    pass
            factor_count += 1

        factors_fallback = {
            k: round(factor_sums[k] / factor_count, 4) if factor_count else 0.0
            for k in factor_keys
        }

        # ---------- Quiz attempts ----------
        rows = service.db.get_quiz_attempts(roadmap_id)

        attempts = [
            {
                "attempt_id": row["id"],
                "topic_id": row["topic_id"],
                "score": int(row["score"]),
                "total": int(row["total"]),
                "prior": float(row["prior"]),
                "posterior": float(row["posterior"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

        # If no direct quiz_attempts, bridge module_attempts
        if not attempts:
            m_rows = service.db.get_module_attempts(roadmap_id)
            if m_rows:
                curr_prior = 0.5
                curriculum = record.get("curriculum") or {}
                weeks = curriculum.get("weeks") or []
                for mr in m_rows:
                    m_idx = int(mr["module_index"])
                    s = int(mr["score"])
                    tot = int(mr["total"])
                    post, _ = probability.bayes_update(curr_prior, s, tot)
                    mod_title = f"Module {m_idx}"
                    for w in weeks:
                        if isinstance(w, dict) and int(w.get("week_number", 0) or 0) == m_idx:
                            mod_title = str(w.get("week_title") or f"Module {m_idx}")
                            break
                    attempts.append({
                        "attempt_id": mr["id"],
                        "topic_id": f"module_{m_idx}",
                        "topic_title": mod_title,
                        "score": s,
                        "total": tot,
                        "prior": round(curr_prior, 4),
                        "posterior": round(post, 4),
                        "created_at": mr["created_at"],
                    })
                    curr_prior = post

        title_by_id = {
            str(t.get("topic_id")): str(t.get("title", "Topic"))
            for t in (record.get("original") or [])
            if isinstance(t, dict)
        }

        for attempt in attempts:
            if "topic_title" not in attempt or not attempt["topic_title"]:
                attempt["topic_title"] = title_by_id.get(
                    attempt["topic_id"], attempt["topic_id"]
                )

        trajectory = [
            {
                "attempt_id": a["attempt_id"],
                "topic_id": a["topic_id"],
                "topic_title": a["topic_title"],
                "prior": a["prior"],
                "posterior": a["posterior"],
                "created_at": a["created_at"],
            }
            for a in attempts
        ]

        has_quiz = bool(attempts)
        latest_quiz = None

        if has_quiz:
            last = attempts[-1]
            topic_id = last["topic_id"]
            score = last["score"]
            total = last["total"]
            prior = last["prior"]

            # Binomial PMF
            pmf = []
            p = prior if 0.0 <= prior <= 1.0 else 0.5
            for k in range(0, total + 1):
                try:
                    pmf.append(round(probability.binomial_exact(total, k, p), 6))
                except Exception:
                    pmf.append(0.0)

            probability_exact = (
                pmf[score] if 0 <= score < len(pmf) else 0.0
            )
            try:
                probability_at_least = round(
                    probability.binomial_at_least(total, score, p), 6
                )
            except Exception:
                probability_at_least = 0.0

            try:
                expected_correct = probability.expected_correct(total, p)
            except Exception:
                expected_correct = round(total * p, 4)

            percentile = round(
                sum(pmf[: score + 1]), 4
            ) if 0 <= score <= total else 0.0

            binomial = {
                "n": total,
                "k": score,
                "p": round(p, 4),
                "probability_exact": probability_exact,
                "probability_at_least": probability_at_least,
                "expected_correct": expected_correct,
                "percentile": percentile,
                "pmf": pmf,
            }

            # Bayes intermediates (recomputed deterministically)
            _, bayes = probability.bayes_update(prior, score, total)
            bayes["posterior"] = last["posterior"]

            # Optimizer decision + factors for this topic
            decision_text = ""
            success_probability = None
            risk = ""
            factors_for_topic = {}

            for item in optimized.get("topics", []) or []:
                topic = item.get("topic") or {}
                if str(topic.get("topic_id")) == topic_id:
                    decision_text = str(item.get("decision", "")).strip()
                    success_probability = float(
                        item.get("success_probability", 0) or 0
                    )
                    risk = str(item.get("risk", ""))
                    factors_for_topic = dict(item.get("factors") or {})
                    break

            latest_quiz = {
                "topic_id": topic_id,
                "topic_title": last["topic_title"],
                "score": score,
                "total": total,
                "accuracy": round(score / total, 4) if total else 0.0,
                "prior": round(prior, 4),
                "posterior": round(last["posterior"], 4),
                "binomial": binomial,
                "bayes": bayes,
                "decision_text": decision_text,
                "success_probability": success_probability,
                "risk": risk,
                "factors": factors_for_topic,
            }

        return jsonify({
            "roadmap_id": roadmap_id,
            "has_quiz": has_quiz,
            "latest_quiz": latest_quiz,
            "plans": plans,
            "recommended_plan": recommended_plan,
            "factors_fallback": factors_fallback,
            "trajectory": trajectory,
        }), 200

    # ===============================================================
    # TODO — LIST
    # ===============================================================

    @app.get("/api/roadmaps/<int:roadmap_id>/todos")
    def list_todos(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        try:
            todos = service.list_todos(roadmap_id, user_id=session["user_id"])
            stats = service.module_stats(roadmap_id, user_id=session["user_id"])
        except LookupError as error:
            return jsonify({"error": str(error)}), 404

        return jsonify({
            "todos": todos,
            "module_stats": stats,
            "all_modules_done": (
                stats["modules_attempted"] >= stats["total_modules"]
                and stats["average"] >= 0.75
            ),
        }), 200

    @app.post("/api/roadmaps/<int:roadmap_id>/todos")
    def create_todo(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        try:
            data = request.get_json(force=True) or {}
        except Exception:
            return jsonify({"error": "invalid JSON body"}), 400

        title = str(data.get("title", "")).strip()
        due_date = data.get("due_date")
        if not title:
            return jsonify({"error": "title is required"}), 400

        try:
            todo = service.add_custom_todo(
                roadmap_id=roadmap_id, user_id=session["user_id"],
                title=title, due_date=due_date,
            )
        except LookupError as error:
            return jsonify({"error": str(error)}), 404
        except ValueError as error:
            return jsonify({"error": str(error)}), 400

        return jsonify({"todo": todo}), 201

    @app.post("/api/roadmaps/<int:roadmap_id>/todos/regroup")
    def regroup_todos(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        try:
            todos = service.regroup_todos(roadmap_id, user_id=session["user_id"])
        except LookupError as error:
            return jsonify({"error": str(error)}), 404
        return jsonify({"todos": todos}), 200

    @app.post("/api/roadmaps/<int:roadmap_id>/todos/backfill")
    def backfill_todos(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        try:
            todos = service.backfill_todos(roadmap_id, user_id=session["user_id"])
        except LookupError as error:
            return jsonify({"error": str(error)}), 404
        return jsonify({"todos": todos}), 200

    def _change_todo_status(todo_id, new_status):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        try:
            todo = service.update_todo(todo_id=todo_id, status=new_status, user_id=session["user_id"])
        except LookupError as error:
            return jsonify({"error": str(error)}), 404
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        return jsonify({"todo": todo}), 200

    @app.post("/api/todos/<int:todo_id>/complete")
    def complete_todo(todo_id):
        return _change_todo_status(todo_id, "done")

    @app.post("/api/todos/<int:todo_id>/skip")
    def skip_todo(todo_id):
        return _change_todo_status(todo_id, "skipped")

    @app.post("/api/todos/<int:todo_id>/pending")
    def pending_todo(todo_id):
        return _change_todo_status(todo_id, "pending")

    @app.delete("/api/todos/<int:todo_id>")
    def delete_todo(todo_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        try:
            service.remove_todo(todo_id=todo_id, user_id=session["user_id"])
        except LookupError as error:
            return jsonify({"error": str(error)}), 404
        return jsonify({"deleted": True, "todo_id": todo_id}), 200

    # ===============================================================
    # MODULE QUIZ
    # ===============================================================

    @app.post("/api/roadmaps/<int:roadmap_id>/module-quiz/generate")
    def module_quiz_generate(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        try:
            data = request.get_json(force=True) or {}
            module_index = int(data.get("module_index", 1))
        except (TypeError, ValueError):
            return jsonify({"error": "invalid module_index"}), 400

        if module_index < 1:
            return jsonify({"error": "module_index must be >= 1"}), 400

        try:
            weeks = service.module_weeks(roadmap_id, session["user_id"], module_index)
        except LookupError as error:
            return jsonify({"error": str(error)}), 404

        if not weeks:
            return jsonify({"error": "module not found"}), 404

        topic_titles = []
        for week in weeks:
            for day in week.get("days", []) or []:
                for sub in day.get("subtopics", []) or []:
                    t = str(sub.get("title", "")).strip()
                    if t and t not in topic_titles:
                        topic_titles.append(t)

        if not topic_titles:
            return jsonify({"error": "no topics found in this module"}), 400

        record = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        subject = str((record.get("profile") or {}).get("subject", "")).strip() if record else ""

        if subject:
            combined_topic = f"{subject}: " + " | ".join(topic_titles[:6])
        else:
            combined_topic = " | ".join(topic_titles[:6])

        seen = session.get("module_quiz_seen_questions") or []

        try:
            questions = service.llm.generate_quiz(
                combined_topic, "medium", 10, avoid_questions=seen,
            )
        except Exception as error:
            return jsonify({"error": str(error)}), 500

        new_texts = [q["question"] for q in questions if isinstance(q, dict) and q.get("question")]
        session["module_quiz_seen_questions"] = (seen + new_texts)[-200:]

        session[f"module_quiz_{module_index}"] = {
            "roadmap_id": roadmap_id,
            "module_index": module_index,
            "weeks": [int(w.get("week_number", 0)) for w in weeks],
            "questions": questions,
        }

        return jsonify({
            "module_index": module_index,
            "weeks": [int(w.get("week_number", 0)) for w in weeks],
            "questions": [{"question": q["question"], "options": q["options"]} for q in questions],
        }), 200

    @app.post("/api/roadmaps/<int:roadmap_id>/module-quiz/grade")
    def module_quiz_grade(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        try:
            data = request.get_json(force=True) or {}
            module_index = int(data.get("module_index", 1))
            answers = data.get("answers", [])
        except (TypeError, ValueError):
            return jsonify({"error": "invalid request"}), 400

        active = session.get(f"module_quiz_{module_index}")
        if not active or active.get("roadmap_id") != roadmap_id:
            return jsonify({"error": "generate the module quiz first"}), 400

        questions = active.get("questions", [])
        if len(answers) != len(questions):
            return jsonify({"error": "answer every question"}), 400

        per_question = []
        correct_count = 0
        for idx, (answer, q) in enumerate(zip(answers, questions)):
            try:
                chosen = int(answer)
            except (TypeError, ValueError):
                chosen = -1
            correct_index = int(q["answer"])
            is_correct = chosen == correct_index
            if is_correct:
                correct_count += 1
            per_question.append({
                "index": idx,
                "your_index": chosen,
                "correct_index": correct_index,
                "correct": is_correct,
            })

        total = len(questions)
        success_rate = correct_count / total if total else 0
        passed = success_rate >= 0.75

        service.record_module_attempt(
            roadmap_id=roadmap_id,
            module_index=module_index,
            score=correct_count,
            total=total,
            user_id=session["user_id"],
        )

        # Synchronize Bayesian mastery and quiz attempts on roadmap topics
        try:
            roadmap_rec = service.db.get_roadmap(roadmap_id, user_id=session["user_id"])
            if roadmap_rec:
                orig_topics = roadmap_rec.get("original") or []
                mod_weeks = service.module_weeks(roadmap_id, session["user_id"], module_index)
                # Safely convert week numbers to integers, skipping invalid entries
                target_nums = set()
                for w in mod_weeks:
                    if isinstance(w, dict):
                        try:
                            week_num = int(w.get("week_number", 0) or 0)
                            target_nums.add(week_num)
                        except (ValueError, TypeError):
                            # Skip invalid week numbers
                            continue

                target_tid = None
                for top in orig_topics:
                    if isinstance(top, dict):
                        try:
                            topic_week_num = int(top.get("week_number", 0) or 0)
                            if topic_week_num in target_nums:
                                target_tid = str(top.get("topic_id"))
                                break
                        except (ValueError, TypeError):
                            # Skip topics with invalid week numbers
                            continue

                if not target_tid and orig_topics:
                    fallback_idx = min(max(0, module_index - 1), len(orig_topics) - 1)
                    fallback_topic = orig_topics[fallback_idx]
                    if isinstance(fallback_topic, dict):
                        try:
                            target_tid = str(fallback_topic.get("topic_id"))
                        except (ValueError, TypeError):
                            pass  # Keep target_tid as None if topic_id is invalid

                if target_tid:
                    service.submit_quiz(
                        roadmap_id=roadmap_id,
                        topic_id=target_tid,
                        score=correct_count,
                        total=total,
                        pass_mark=75,
                        user_id=session["user_id"],
                    )
        except Exception:
            # Log the error in production environments; for now, we continue
            # since the module attempt has already been recorded successfully
            pass

        todo_deleted = False
        if passed:
            todos = service.list_todos(roadmap_id, session["user_id"])
            for t in todos:
                if int(t.get("week_number", -1)) == module_index:
                    try:
                        service.update_todo(todo_id=t["id"], status="done", user_id=session["user_id"])
                        service.remove_todo(todo_id=t["id"], user_id=session["user_id"])
                        todo_deleted = True
                    except LookupError:
                        pass
                    break

        session.pop(f"module_quiz_{module_index}", None)
        stats = service.module_stats(roadmap_id, session["user_id"])

        return jsonify({
            "module_index": module_index,
            "score": correct_count,
            "total": total,
            "success_rate": round(success_rate, 3),
            "passed": passed,
            "per_question": per_question,
            "todo_deleted": todo_deleted,
            "module_stats": stats,
            "all_modules_done": (
                stats["modules_attempted"] >= stats["total_modules"]
                and stats["average"] >= 0.75
            ),
        }), 200

    # ===============================================================
    # FINAL QUIZ
    # ===============================================================

    @app.post("/api/roadmaps/<int:roadmap_id>/final-quiz/generate")
    def final_quiz_generate(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        try:
            stats = service.module_stats(roadmap_id, user_id=session["user_id"])
        except LookupError as error:
            return jsonify({"error": str(error)}), 404

        if stats["modules_attempted"] < stats["total_modules"]:
            return jsonify({
                "error": (
                    f"Attempt all modules first. "
                    f"Attempted {stats['modules_attempted']} of {stats['total_modules']}."
                )
            }), 403

        if stats["average"] < 0.75:
            return jsonify({
                "error": (
                    f"Average success rate is {round(stats['average'] * 100)}% — "
                    "need ≥ 75% to unlock the Final Module Test. "
                    "Retake modules to raise your average."
                )
            }), 403

        record = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        if not record:
            return jsonify({"error": "roadmap not found"}), 404

        curriculum = record.get("curriculum") or {}
        weeks = curriculum.get("weeks") or []

        topic_titles = []
        for week in weeks:
            for day in week.get("days", []) or []:
                for sub in day.get("subtopics", []) or []:
                    t = str(sub.get("title", "")).strip()
                    if t and t not in topic_titles:
                        topic_titles.append(t)

        if not topic_titles:
            return jsonify({"error": "no topics found"}), 400

        subject = str((record.get("profile") or {}).get("subject", "")).strip()
        count = max(10, len(weeks) * 3)

        if subject:
            combined_topic = f"{subject}: " + " | ".join(topic_titles[:15])
        else:
            combined_topic = " | ".join(topic_titles[:15])

        seen_final = session.get("final_quiz_seen_questions") or []
        seen_module = session.get("module_quiz_seen_questions") or []
        combined_seen = (seen_module + seen_final)[-40:]

        try:
            questions = service.llm.generate_quiz(
                combined_topic, "hard", count, avoid_questions=combined_seen,
            )
        except Exception as error:
            return jsonify({"error": str(error)}), 500

        new_texts = [q["question"] for q in questions if isinstance(q, dict) and q.get("question")]
        session["final_quiz_seen_questions"] = (seen_final + new_texts)[-200:]

        session["final_quiz"] = {"roadmap_id": roadmap_id, "questions": questions}

        return jsonify({
            "covers_weeks": [int(w.get("week_number", 0)) for w in weeks],
            "questions": [{"question": q["question"], "options": q["options"]} for q in questions],
        }), 200

    @app.post("/api/roadmaps/<int:roadmap_id>/final-quiz/grade")
    def final_quiz_grade(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        active = session.get("final_quiz")
        if not active or active.get("roadmap_id") != roadmap_id:
            return jsonify({"error": "generate the final quiz first"}), 400

        try:
            answers = request.get_json(force=True).get("answers", [])
        except Exception:
            return jsonify({"error": "invalid JSON body"}), 400

        questions = active.get("questions", [])
        if len(answers) != len(questions):
            return jsonify({"error": "answer every question"}), 400

        per_question = []
        correct_count = 0
        wrong_topics = []

        for idx, (answer, q) in enumerate(zip(answers, questions)):
            try:
                chosen = int(answer)
            except (TypeError, ValueError):
                chosen = -1
            correct_index = int(q["answer"])
            is_correct = chosen == correct_index
            if is_correct:
                correct_count += 1
            else:
                wrong_topics.append(str(q.get("question", ""))[:80])
            per_question.append({
                "index": idx,
                "your_index": chosen,
                "correct_index": correct_index,
                "correct": is_correct,
            })

        total = len(questions)
        success_rate = correct_count / total if total else 0
        passed = success_rate >= 0.75

        session.pop("final_quiz", None)

        return jsonify({
            "score": correct_count,
            "total": total,
            "success_rate": round(success_rate, 3),
            "passed": passed,
            "per_question": per_question,
            "focus_topics": wrong_topics,
        }), 200

    # ===============================================================
    # LEGACY PROGRESS QUIZ
    # ===============================================================

    @app.post("/api/roadmaps/<int:roadmap_id>/progress-quiz/generate")
    def progress_quiz_generate(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        roadmap = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        if not roadmap:
            return jsonify({"error": "roadmap not found"}), 404

        try:
            data = request.get_json(force=True) or {}
            week_number = int(data.get("week_number", 0))
            difficulty = str(data.get("difficulty", "medium")).lower()
            count = int(data.get("count", 10))
        except (TypeError, ValueError):
            return jsonify({"error": "invalid progress-quiz parameters"}), 400

        if count < 10:
            return jsonify({"error": "progress quizzes require at least 10 questions"}), 400
        if count > 20:
            count = 20
        if difficulty not in {"easy", "medium", "hard"}:
            difficulty = "medium"
        if week_number <= 0:
            return jsonify({"error": "week_number is required"}), 400

        curriculum = roadmap.get("curriculum") or {}
        weeks = curriculum.get("weeks") or []

        allowed_weeks = {week_number}
        if week_number > 1:
            allowed_weeks.add(week_number - 1)

        topic_titles = []
        for week in weeks:
            try:
                wn = int(week.get("week_number", 0))
            except (TypeError, ValueError):
                continue
            if wn not in allowed_weeks:
                continue
            for day in week.get("days", []) or []:
                for subtopic in day.get("subtopics", []) or []:
                    title = str(subtopic.get("title", "")).strip()
                    if title and title not in topic_titles:
                        topic_titles.append(title)

        if not topic_titles:
            for t in roadmap.get("original", []):
                title = str(t.get("title", "")).strip()
                if title and title not in topic_titles:
                    topic_titles.append(title)

        if not topic_titles:
            return jsonify({"error": "no topics found for this week"}), 400

        subject = str((roadmap.get("profile") or {}).get("subject", "")).strip()
        if subject:
            combined_topic = f"{subject}: " + " | ".join(topic_titles[:4])
        else:
            combined_topic = " | ".join(topic_titles[:4])

        questions = service.llm.generate_quiz(combined_topic, difficulty, count)

        session["active_progress_quiz"] = {
            "roadmap_id": roadmap_id,
            "week_number": week_number,
            "topic_titles": topic_titles,
            "questions": questions,
        }

        return jsonify({
            "week_number": week_number,
            "topic_titles": topic_titles,
            "questions": [{"question": q["question"], "options": q["options"]} for q in questions],
        }), 200

    @app.post("/api/roadmaps/<int:roadmap_id>/progress-quiz/grade")
    def progress_quiz_grade(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        active = session.get("active_progress_quiz", {})
        if active.get("roadmap_id") != roadmap_id:
            return jsonify({"error": "generate a progress quiz first"}), 400

        answers = request.get_json(force=True).get("answers", [])
        questions = active.get("questions", [])
        if len(answers) != len(questions):
            return jsonify({"error": "answer every question"}), 400

        try:
            per_question = []
            for answer, question in zip(answers, questions):
                try:
                    a = int(answer)
                except (TypeError, ValueError):
                    a = -1
                correct = int(question["answer"])
                per_question.append(a == correct)
            score = sum(per_question)
            total = len(questions)
        except (TypeError, KeyError, ValueError):
            return jsonify({"error": "quiz answers must be numeric"}), 400

        roadmap = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        if not roadmap:
            return jsonify({"error": "roadmap not found"}), 404

        week_number = int(active.get("week_number", 0))
        topic_id = None
        for topic in roadmap.get("original", []):
            try:
                tn = int(topic.get("week_number", 0))
            except (TypeError, ValueError):
                tn = 0
            if tn == week_number:
                topic_id = topic.get("topic_id")
                break
        if topic_id is None and roadmap.get("original"):
            topic_id = roadmap["original"][0].get("topic_id")
        if topic_id is None:
            return jsonify({"error": "no topic available for this week"}), 400

        weak_points, strong_points = [], []
        topic_titles = active.get("topic_titles", [])
        if per_question:
            accuracy = score / total
            if accuracy >= 0.8:
                strong_points = topic_titles[:2]
            elif accuracy >= 0.5:
                strong_points = topic_titles[:1]
                weak_points = topic_titles[1:2]
            else:
                weak_points = topic_titles[:2]

        try:
            result = service.submit_quiz(
                roadmap_id=roadmap_id, topic_id=topic_id,
                score=score, total=total, user_id=session["user_id"],
            )
        except LookupError as error:
            return jsonify({"error": str(error)}), 404
        except (TypeError, KeyError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

        session.pop("active_progress_quiz", None)

        return jsonify({
            "week_number": week_number,
            "score": score, "total": total,
            "weak_points": weak_points, "strong_points": strong_points,
            "prior_mastery": result["prior_mastery"],
            "posterior_mastery": result["posterior_mastery"],
            "binomial": result["binomial"], "bayes": result["bayes"],
            "topic_status": result["topic_status"],
            "adaptation_reason": result["adaptation_reason"],
            "optimized": result["optimized"], "curriculum": result["curriculum"],
            "topic_id": topic_id, "disclaimer": result["disclaimer"],
        }), 200

    # ===============================================================
    # REGENERATE
    # ===============================================================

    @app.post("/api/roadmaps/<int:roadmap_id>/regenerate")
    def regenerate_roadmap(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        record = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        if not record:
            return jsonify({"error": "roadmap not found"}), 404

        profile_data = dict(record.get("profile", {}))
        profile_data.pop("available_hours", None)

        try:
            profile = LearnerProfile(**profile_data)
        except (TypeError, ValueError) as error:
            return jsonify({"error": f"cannot reconstruct learner profile: {error}"}), 400

        knowledge_state = dict(record.get("mastery") or {})
        module_attempts = service.db.get_latest_module_attempts(roadmap_id)
        curriculum = record.get("curriculum") or {}
        weeks = curriculum.get("weeks") or []
        for m_idx, att in module_attempts.items():
            rate = att.get("success_rate", 0.0)
            m_weeks = [w for w in weeks if (int(w.get("week_number", 0) or 0) + 1) // 2 == m_idx]
            for w in m_weeks:
                # Map week to topic_id using the same logic as in module_quiz_grade
                week_num = int(w.get("week_number", 0) or 0)
                # Find topic_id for this week number
                topic_id = None
                for topic in record.get("original", []):
                    if isinstance(topic, dict) and int(topic.get("week_number", 0) or 0) == week_num:
                        topic_id = str(topic.get("topic_id"))
                        break
                if topic_id and topic_id not in knowledge_state:
                    # Only update if we don't already have quiz data for this topic
                    knowledge_state[topic_id] = round(rate, 2)

        try:
            new_roadmap = service.create_roadmap(
                profile,
                user_id=session["user_id"],
                parent_roadmap_id=roadmap_id,
                knowledge_state=knowledge_state,
            )
        except (TypeError, KeyError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

        session.pop("module_quiz_seen_questions", None)
        session.pop("final_quiz_seen_questions", None)

        return jsonify(new_roadmap), 201

    # ===============================================================
    # PDF
    # ===============================================================

    @app.get("/api/roadmaps/<int:roadmap_id>/pdf")
    def roadmap_pdf(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        roadmap = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        if not roadmap:
            return jsonify({"error": "roadmap not found"}), 404

        try:
            pdf = build_roadmap_pdf(roadmap)
            safe_subject = (
                str(roadmap.get("profile", {}).get("subject", "learning-roadmap"))
                .strip().lower().replace(" ", "-")
            )
            if not safe_subject:
                safe_subject = "learning-roadmap"
            return send_file(
                pdf, mimetype="application/pdf", as_attachment=True,
                download_name=f"iala-{safe_subject}-roadmap.pdf",
            )
        except Exception as error:
            app.logger.exception("PDF generation failed")
            return jsonify({"error": f"Unable to generate PDF: {error}"}), 500

    # ===============================================================
    # TEST TAB (standalone) — kept for backward compatibility
    # ===============================================================

    @app.post("/api/roadmaps/<int:roadmap_id>/quiz")
    def quiz(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401
        try:
            data = request.get_json(force=True)
            result = service.submit_quiz(
                roadmap_id=roadmap_id,
                topic_id=str(data["topic_id"]),
                score=int(data["score"]),
                total=int(data["total"]),
                pass_mark=int(data.get("pass_mark", 70)),
                user_id=session["user_id"],
            )
            return jsonify(result)
        except LookupError as error:
            return jsonify({"error": str(error)}), 404
        except (TypeError, KeyError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    @app.post("/api/roadmaps/<int:roadmap_id>/quiz/generate")
    def generate_quiz(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        roadmap = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        if not roadmap:
            return jsonify({"error": "roadmap not found"}), 404

        try:
            data = request.get_json(force=True)
            topic_id = str(data.get("topic_id", ""))
            count = int(data.get("count", 5))
            difficulty = str(data.get("difficulty", "medium"))
        except (TypeError, ValueError):
            return jsonify({"error": "invalid quiz parameters"}), 400

        topic = next(
            (item for item in roadmap["original"] if item["topic_id"] == topic_id), None,
        )
        if not topic or not 3 <= count <= 15 or difficulty not in {"easy", "medium", "hard"}:
            return jsonify({"error": "select a topic, difficulty, and 3–15 questions"}), 400

        subject = str((roadmap.get("profile") or {}).get("subject", "")).strip()
        topic_title = topic["title"]
        if subject and subject.lower() not in topic_title.lower():
            quiz_topic = f"{subject}: {topic_title}"
        else:
            quiz_topic = topic_title

        questions = service.llm.generate_quiz(quiz_topic, difficulty, count)
        session["active_quiz"] = {
            "roadmap_id": roadmap_id, "topic_id": topic_id, "questions": questions,
        }
        return jsonify({
            "questions": [{"question": q["question"], "options": q["options"]} for q in questions],
        })

    @app.post("/api/roadmaps/<int:roadmap_id>/quiz/grade")
    def grade_quiz(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        active = session.get("active_quiz", {})
        if active.get("roadmap_id") != roadmap_id:
            return jsonify({"error": "generate a quiz first"}), 400

        answers = request.get_json(force=True).get("answers", [])
        questions = active.get("questions", [])
        if len(answers) != len(questions):
            return jsonify({"error": "answer every question"}), 400

        try:
            score = sum(int(a) == q["answer"] for a, q in zip(answers, questions))
        except (TypeError, ValueError):
            return jsonify({"error": "quiz answers must be numeric"}), 400

        roadmap = service.get_roadmap(roadmap_id, user_id=session["user_id"])
        if not roadmap:
            return jsonify({"error": "roadmap not found"}), 404

        prior = roadmap["mastery"].get(active["topic_id"], 0.5)
        posterior, bayes = service.probability.bayes_update(prior, score, len(questions))

        binomial = {
            "probability_exact_score": service.probability.binomial_exact(len(questions), score, prior),
            "probability_at_least_score": service.probability.binomial_at_least(len(questions), score, prior),
            "expected_correct": service.probability.expected_correct(len(questions), prior),
        }

        session["graded_quiz"] = {
            "roadmap_id": roadmap_id, "topic_id": active["topic_id"],
            "score": score, "total": len(questions),
        }

        return jsonify({
            "score": score, "total": len(questions),
            "prior_mastery": prior, "posterior_mastery": posterior,
            "binomial": binomial, "bayes": bayes,
            "explanations": [q.get("explanation", "") for q in questions],
        })

    @app.post("/api/roadmaps/<int:roadmap_id>/quiz/adapt")
    def adapt_graded_quiz(roadmap_id):
        if not session.get("user_id"):
            return jsonify({"error": "authentication required"}), 401

        quiz = session.get("graded_quiz", {})
        if not quiz or quiz.get("roadmap_id") != roadmap_id or quiz.get("topic_id") is None:
            return jsonify({"error": "grade a quiz before adapting"}), 400

        try:
            result = service.submit_quiz(
                roadmap_id=roadmap_id,
                topic_id=quiz["topic_id"],
                score=quiz["score"],
                total=quiz["total"],
                user_id=session["user_id"],
            )
            session.pop("graded_quiz", None)
            session.pop("active_quiz", None)
            return jsonify(result)
        except LookupError as error:
            return jsonify({"error": str(error)}), 404
        except (TypeError, KeyError, ValueError) as error:
            return jsonify({"error": str(error)}), 400

    return app


def parse_profile(data):
    if not isinstance(data, dict):
        raise ValueError("JSON object required")

    subject = str(data["subject"]).strip()
    if not subject:
        raise ValueError("subject is required")

    hours = float(data["study_hours_per_day"])
    days = int(data["duration_days"])
    if hours < 0:
        raise ValueError("study hours must be >= 0")
    if days <= 0:
        raise ValueError("duration days must be positive")

    preferences = [str(i).strip() for i in data.get("preferences", []) if str(i).strip()]
    prior_knowledge = [str(i).strip() for i in data.get("prior_knowledge", []) if str(i).strip()]

    return LearnerProfile(
        subject=subject,
        current_level=str(data.get("current_level", "beginner")),
        target_level=str(data.get("target_level", "intermediate")),
        study_hours_per_day=hours,
        duration_days=days,
        preferences=preferences,
        prior_knowledge=prior_knowledge,
    )


if __name__ == "__main__":
    create_app().run(debug=True)