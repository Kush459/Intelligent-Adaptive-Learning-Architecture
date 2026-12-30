import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any


class Database:
    """
    SQLite persistence layer for IALA.

    Existing databases are migrated in place. Tables are never unnecessarily
    recreated.
    """

    def __init__(self, path: str):
        self.path = path

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Initialization / migration
    # ------------------------------------------------------------------

    def initialize(self):

        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS learning_goals (
                    id INTEGER PRIMARY KEY,
                    profile_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS roadmaps (
                    id INTEGER PRIMARY KEY,
                    goal_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    original_json TEXT NOT NULL,
                    optimized_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(goal_id) REFERENCES learning_goals(id)
                );

                CREATE TABLE IF NOT EXISTS topic_mastery (
                    roadmap_id INTEGER NOT NULL,
                    topic_id TEXT NOT NULL,
                    mastery REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(roadmap_id, topic_id)
                );

                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id INTEGER PRIMARY KEY,
                    roadmap_id INTEGER NOT NULL,
                    topic_id TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    total INTEGER NOT NULL,
                    binomial_json TEXT NOT NULL,
                    prior REAL NOT NULL,
                    posterior REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS adaptations (
                    id INTEGER PRIMARY KEY,
                    roadmap_id INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS todos (
                    id INTEGER PRIMARY KEY,
                    roadmap_id INTEGER NOT NULL,
                    user_id INTEGER,
                    week_number INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    due_date TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(roadmap_id) REFERENCES roadmaps(id)
                );

                CREATE INDEX IF NOT EXISTS idx_todos_roadmap
                    ON todos(roadmap_id);

                CREATE INDEX IF NOT EXISTS idx_todos_user
                    ON todos(user_id);

                CREATE TABLE IF NOT EXISTS module_attempts (
                    id INTEGER PRIMARY KEY,
                    roadmap_id INTEGER NOT NULL,
                    user_id INTEGER,
                    module_index INTEGER NOT NULL,
                    score INTEGER NOT NULL,
                    total INTEGER NOT NULL,
                    success_rate REAL NOT NULL,
                    passed INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(roadmap_id) REFERENCES roadmaps(id)
                );

                CREATE INDEX IF NOT EXISTS idx_module_attempts_roadmap
                    ON module_attempts(roadmap_id, module_index);
                """
            )

            self._add_column_if_missing(conn, "learning_goals", "user_id", "INTEGER")
            self._add_column_if_missing(conn, "roadmaps", "curriculum_json", "TEXT")
            self._add_column_if_missing(conn, "roadmaps", "user_id", "INTEGER")
            self._add_column_if_missing(conn, "roadmaps", "parent_roadmap_id", "INTEGER")

    @staticmethod
    def _add_column_if_missing(conn, table, column, definition):
        columns = conn.execute(f"PRAGMA table_info({table})").fetchall()
        existing = {row["name"] for row in columns}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    def create_user(self, name, email, password_hash):
        try:
            with self.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO users(name, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (name, email, password_hash, datetime.now(timezone.utc).isoformat()),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def get_user_by_email(self, email):
        with self.connection() as conn:
            return conn.execute(
                "SELECT id, name, email, password_hash FROM users WHERE email = ?",
                (email,),
            ).fetchone()

    # ------------------------------------------------------------------
    # Roadmap creation
    # ------------------------------------------------------------------

    def create_roadmap(
        self,
        profile,
        source,
        original,
        optimized,
        curriculum=None,
        user_id=None,
        parent_roadmap_id=None,
    ):
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            goal_cursor = conn.execute(
                """
                INSERT INTO learning_goals(profile_json, created_at, user_id)
                VALUES (?, ?, ?)
                """,
                (json.dumps(profile), now, user_id),
            )
            goal_id = goal_cursor.lastrowid

            roadmap_cursor = conn.execute(
                """
                INSERT INTO roadmaps(
                    goal_id, source, original_json, optimized_json,
                    created_at, curriculum_json, user_id, parent_roadmap_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    goal_id, source,
                    json.dumps(original), json.dumps(optimized), now,
                    json.dumps(curriculum) if curriculum is not None else None,
                    user_id, parent_roadmap_id,
                ),
            )
            return int(roadmap_cursor.lastrowid)

    # ------------------------------------------------------------------
    # Roadmap retrieval
    # ------------------------------------------------------------------

    def get_roadmap(self, roadmap_id, user_id=None):
        with self.connection() as conn:
            if user_id is None:
                row = conn.execute(
                    "SELECT * FROM roadmaps WHERE id = ?", (roadmap_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM roadmaps WHERE id = ? AND user_id = ?",
                    (roadmap_id, user_id),
                ).fetchone()

            if not row:
                return None

            profile = conn.execute(
                "SELECT profile_json FROM learning_goals WHERE id = ?",
                (row["goal_id"],),
            ).fetchone()

            mastery_rows = conn.execute(
                "SELECT topic_id, mastery FROM topic_mastery WHERE roadmap_id = ?",
                (roadmap_id,),
            ).fetchall()

            curriculum = None
            if "curriculum_json" in row.keys():
                raw = row["curriculum_json"]
                if raw:
                    try:
                        curriculum = json.loads(raw)
                    except (TypeError, json.JSONDecodeError):
                        curriculum = None

            parent_id = row["parent_roadmap_id"] if "parent_roadmap_id" in row.keys() else None

            return {
                "id": row["id"],
                "user_id": row["user_id"] if "user_id" in row.keys() else None,
                "parent_roadmap_id": parent_id,
                "profile": json.loads(profile["profile_json"]),
                "source": row["source"],
                "original": json.loads(row["original_json"]),
                "optimized": json.loads(row["optimized_json"]),
                "curriculum": curriculum,
                "mastery": {item["topic_id"]: item["mastery"] for item in mastery_rows},
            }

    def get_latest_roadmap_id(self, user_id):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT id FROM roadmaps WHERE user_id = ? ORDER BY id DESC LIMIT 1",
                (user_id,),
            ).fetchone()
            return int(row["id"]) if row else None

    # ------------------------------------------------------------------
    # Quiz / mastery / adaptation
    # ------------------------------------------------------------------

    def record_quiz(
        self, roadmap_id, topic_id, score, total,
        binomial, prior, posterior, optimized, reason,
    ):
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO quiz_attempts(
                    roadmap_id, topic_id, score, total,
                    binomial_json, prior, posterior, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (roadmap_id, topic_id, score, total,
                 json.dumps(binomial), prior, posterior, now),
            )
            conn.execute(
                """
                INSERT INTO topic_mastery(roadmap_id, topic_id, mastery, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(roadmap_id, topic_id)
                DO UPDATE SET mastery = excluded.mastery, updated_at = excluded.updated_at
                """,
                (roadmap_id, topic_id, posterior, now),
            )
            conn.execute(
                "UPDATE roadmaps SET optimized_json = ? WHERE id = ?",
                (json.dumps(optimized), roadmap_id),
            )
            conn.execute(
                """
                INSERT INTO adaptations(roadmap_id, reason, details_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (roadmap_id, reason, json.dumps(optimized), now),
            )

    # ------------------------------------------------------------------
    # To-dos
    # ------------------------------------------------------------------

    def create_todos_bulk(self, roadmap_id, user_id, todos):
        if not todos:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            inserted = 0
            for item in todos:
                try:
                    week_number = int(item.get("week_number", 0))
                except (TypeError, ValueError):
                    continue
                title = str(item.get("title", "")).strip()
                if not title:
                    continue
                due_date = item.get("due_date")
                if due_date is not None:
                    due_date = str(due_date).strip() or None
                status = str(item.get("status", "pending")).strip() or "pending"
                conn.execute(
                    """
                    INSERT INTO todos(
                        roadmap_id, user_id, week_number, title,
                        due_date, status, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (roadmap_id, user_id, week_number, title,
                     due_date, status, now, now),
                )
                inserted += 1
            return inserted

    def get_todos(self, roadmap_id, user_id=None):
        with self.connection() as conn:
            if user_id is None:
                rows = conn.execute(
                    "SELECT * FROM todos WHERE roadmap_id = ? ORDER BY week_number ASC, id ASC",
                    (roadmap_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM todos WHERE roadmap_id = ? AND user_id = ? ORDER BY week_number ASC, id ASC",
                    (roadmap_id, user_id),
                ).fetchall()

            return [
                {
                    "id": row["id"],
                    "roadmap_id": row["roadmap_id"],
                    "user_id": row["user_id"],
                    "week_number": row["week_number"],
                    "title": row["title"],
                    "due_date": row["due_date"],
                    "status": row["status"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
                for row in rows
            ]

    def update_todo_status(self, todo_id, status, user_id=None):
        status = str(status).strip().lower()
        if status not in {"pending", "done", "skipped"}:
            raise ValueError("status must be one of: pending, done, skipped")
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            if user_id is None:
                cursor = conn.execute(
                    "UPDATE todos SET status = ?, updated_at = ? WHERE id = ?",
                    (status, now, todo_id),
                )
            else:
                cursor = conn.execute(
                    "UPDATE todos SET status = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                    (status, now, todo_id, user_id),
                )
            return cursor.rowcount > 0

    def delete_todo(self, todo_id, user_id=None):
        with self.connection() as conn:
            if user_id is None:
                cursor = conn.execute("DELETE FROM todos WHERE id = ?", (todo_id,))
            else:
                cursor = conn.execute(
                    "DELETE FROM todos WHERE id = ? AND user_id = ?",
                    (todo_id, user_id),
                )
            return cursor.rowcount > 0

    def get_todo(self, todo_id, user_id=None):
        with self.connection() as conn:
            if user_id is None:
                row = conn.execute("SELECT * FROM todos WHERE id = ?", (todo_id,)).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM todos WHERE id = ? AND user_id = ?",
                    (todo_id, user_id),
                ).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "roadmap_id": row["roadmap_id"],
                "user_id": row["user_id"],
                "week_number": row["week_number"],
                "title": row["title"],
                "due_date": row["due_date"],
                "status": row["status"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    # ------------------------------------------------------------------
    # Module attempts (NEW)
    # ------------------------------------------------------------------

    def record_module_attempt(
        self, roadmap_id, module_index, score, total,
        user_id=None, passed=None,
    ):
        success_rate = (score / total) if total else 0.0
        if passed is None:
            passed = 1 if success_rate >= 0.75 else 0
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO module_attempts(
                    roadmap_id, user_id, module_index,
                    score, total, success_rate, passed, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (roadmap_id, user_id, module_index,
                 score, total, round(success_rate, 4), int(passed), now),
            )

    def get_latest_module_attempts(self, roadmap_id):
        """
        Return {module_index: {score, total, success_rate, passed, created_at}}
        picking only the latest row per module_index.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT m1.*
                FROM module_attempts m1
                INNER JOIN (
                    SELECT module_index, MAX(id) AS max_id
                    FROM module_attempts
                    WHERE roadmap_id = ?
                    GROUP BY module_index
                ) m2 ON m1.id = m2.max_id
                WHERE m1.roadmap_id = ?
                """,
                (roadmap_id, roadmap_id),
            ).fetchall()

            return {
                int(row["module_index"]): {
                    "id": row["id"],
                    "score": row["score"],
                    "total": row["total"],
                    "success_rate": row["success_rate"],
                    "passed": bool(row["passed"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            }

    def get_module_average(self, roadmap_id, total_modules_expected=0):
        """
        Return (average_success_rate, modules_attempted, modules_passed).
        average over LATEST attempt per module.
        """
        latest = self.get_latest_module_attempts(roadmap_id)
        if not latest:
            return (0.0, 0, 0)

        rates = [v["success_rate"] for v in latest.values()]
        passed_count = sum(1 for v in latest.values() if v["passed"])
        avg = sum(rates) / len(rates)
        return (round(avg, 4), len(latest), passed_count)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def roadmap_belongs_to_user(self, roadmap_id, user_id):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT id FROM roadmaps WHERE id = ? AND user_id = ?",
                (roadmap_id, user_id),
            ).fetchone()
            return row is not None