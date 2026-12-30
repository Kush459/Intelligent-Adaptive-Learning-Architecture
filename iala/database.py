import json
from contextlib import contextmanager
from datetime import datetime, timezone

import pymysql
from pymysql.cursors import DictCursor


class Database:
    """
    MySQL persistence layer for IALA.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 3306,
        user: str = "iala_user",
        password: str = "",
        database: str = "iala",
    ):
        self.host = host
        self.port = int(port)
        self.user = user
        self.password = password
        self.database = database

    @contextmanager
    def connection(self):
        conn = pymysql.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database,
            charset="utf8mb4",
            cursorclass=DictCursor,
            autocommit=False,
            connect_timeout=10,
        )
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(self):
        statements = [
            """
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                email VARCHAR(255) NOT NULL UNIQUE,
                password_hash VARCHAR(255) NOT NULL,
                created_at VARCHAR(64) NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """,
            """
            CREATE TABLE IF NOT EXISTS learning_goals (
                id INT AUTO_INCREMENT PRIMARY KEY,
                profile_json LONGTEXT NOT NULL,
                created_at VARCHAR(64) NOT NULL,
                user_id INT NULL,
                INDEX idx_learning_goals_user (user_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """,
            """
            CREATE TABLE IF NOT EXISTS roadmaps (
                id INT AUTO_INCREMENT PRIMARY KEY,
                goal_id INT NOT NULL,
                source TEXT NOT NULL,
                original_json LONGTEXT NOT NULL,
                optimized_json LONGTEXT NOT NULL,
                created_at VARCHAR(64) NOT NULL,
                curriculum_json LONGTEXT NULL,
                user_id INT NULL,
                parent_roadmap_id INT NULL,
                INDEX idx_roadmaps_user (user_id),
                FOREIGN KEY (goal_id) REFERENCES learning_goals(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """,
            """
            CREATE TABLE IF NOT EXISTS topic_mastery (
                roadmap_id INT NOT NULL,
                topic_id VARCHAR(191) NOT NULL,
                mastery DOUBLE NOT NULL,
                updated_at VARCHAR(64) NOT NULL,
                PRIMARY KEY (roadmap_id, topic_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """,
            """
            CREATE TABLE IF NOT EXISTS quiz_attempts (
                id INT AUTO_INCREMENT PRIMARY KEY,
                roadmap_id INT NOT NULL,
                topic_id VARCHAR(191) NOT NULL,
                score INT NOT NULL,
                total INT NOT NULL,
                binomial_json LONGTEXT NOT NULL,
                prior DOUBLE NOT NULL,
                posterior DOUBLE NOT NULL,
                created_at VARCHAR(64) NOT NULL,
                INDEX idx_quiz_attempts_roadmap (roadmap_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """,
            """
            CREATE TABLE IF NOT EXISTS adaptations (
                id INT AUTO_INCREMENT PRIMARY KEY,
                roadmap_id INT NOT NULL,
                reason TEXT NOT NULL,
                details_json LONGTEXT NOT NULL,
                created_at VARCHAR(64) NOT NULL,
                INDEX idx_adaptations_roadmap (roadmap_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """,
            """
            CREATE TABLE IF NOT EXISTS todos (
                id INT AUTO_INCREMENT PRIMARY KEY,
                roadmap_id INT NOT NULL,
                user_id INT NULL,
                week_number INT NOT NULL,
                title VARCHAR(500) NOT NULL,
                due_date VARCHAR(32) NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'pending',
                created_at VARCHAR(64) NOT NULL,
                updated_at VARCHAR(64) NOT NULL,
                INDEX idx_todos_roadmap (roadmap_id),
                INDEX idx_todos_user (user_id),
                FOREIGN KEY (roadmap_id) REFERENCES roadmaps(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """,
            """
            CREATE TABLE IF NOT EXISTS module_attempts (
                id INT AUTO_INCREMENT PRIMARY KEY,
                roadmap_id INT NOT NULL,
                user_id INT NULL,
                module_index INT NOT NULL,
                score INT NOT NULL,
                total INT NOT NULL,
                success_rate DOUBLE NOT NULL,
                passed TINYINT(1) NOT NULL,
                created_at VARCHAR(64) NOT NULL,
                INDEX idx_module_attempts_roadmap (roadmap_id, module_index),
                FOREIGN KEY (roadmap_id) REFERENCES roadmaps(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """,
        ]
        with self.connection() as conn:
            with conn.cursor() as cur:
                for sql in statements:
                    cur.execute(sql)

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    def create_user(self, name, email, password_hash):
        try:
            with self.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO users(name, email, password_hash, created_at)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (name, email, password_hash, datetime.now(timezone.utc).isoformat()),
                    )
            return True
        except pymysql.err.IntegrityError:
            return False

    def get_user_by_email(self, email):
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name, email, password_hash FROM users WHERE email = %s",
                    (email,),
                )
                return cur.fetchone()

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
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO learning_goals(profile_json, created_at, user_id)
                    VALUES (%s, %s, %s)
                    """,
                    (json.dumps(profile), now, user_id),
                )
                goal_id = cur.lastrowid

                cur.execute(
                    """
                    INSERT INTO roadmaps(
                        goal_id, source, original_json, optimized_json,
                        created_at, curriculum_json, user_id, parent_roadmap_id
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        goal_id, source,
                        json.dumps(original), json.dumps(optimized), now,
                        json.dumps(curriculum) if curriculum is not None else None,
                        user_id, parent_roadmap_id,
                    ),
                )
                return int(cur.lastrowid)

    # ------------------------------------------------------------------
    # Roadmap retrieval
    # ------------------------------------------------------------------

    def get_roadmap(self, roadmap_id, user_id=None):
        with self.connection() as conn:
            with conn.cursor() as cur:
                if user_id is None:
                    cur.execute("SELECT * FROM roadmaps WHERE id = %s", (roadmap_id,))
                else:
                    cur.execute(
                        "SELECT * FROM roadmaps WHERE id = %s AND user_id = %s",
                        (roadmap_id, user_id),
                    )
                row = cur.fetchone()

                if not row:
                    return None

                cur.execute(
                    "SELECT profile_json FROM learning_goals WHERE id = %s",
                    (row["goal_id"],),
                )
                profile = cur.fetchone()

                cur.execute(
                    "SELECT topic_id, mastery FROM topic_mastery WHERE roadmap_id = %s",
                    (roadmap_id,),
                )
                mastery_rows = cur.fetchall()

            curriculum = None
            raw = row.get("curriculum_json")
            if raw:
                try:
                    curriculum = json.loads(raw)
                except (TypeError, json.JSONDecodeError):
                    curriculum = None

            return {
                "id": row["id"],
                "user_id": row.get("user_id"),
                "parent_roadmap_id": row.get("parent_roadmap_id"),
                "profile": json.loads(profile["profile_json"]),
                "source": row["source"],
                "original": json.loads(row["original_json"]),
                "optimized": json.loads(row["optimized_json"]),
                "curriculum": curriculum,
                "mastery": {item["topic_id"]: item["mastery"] for item in mastery_rows},
            }

    def get_latest_roadmap_id(self, user_id):
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM roadmaps WHERE user_id = %s ORDER BY id DESC LIMIT 1",
                    (user_id,),
                )
                row = cur.fetchone()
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
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO quiz_attempts(
                        roadmap_id, topic_id, score, total,
                        binomial_json, prior, posterior, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (roadmap_id, topic_id, score, total,
                     json.dumps(binomial), prior, posterior, now),
                )
                cur.execute(
                    """
                    INSERT INTO topic_mastery(roadmap_id, topic_id, mastery, updated_at)
                    VALUES (%s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        mastery = VALUES(mastery),
                        updated_at = VALUES(updated_at)
                    """,
                    (roadmap_id, topic_id, posterior, now),
                )
                cur.execute(
                    "UPDATE roadmaps SET optimized_json = %s WHERE id = %s",
                    (json.dumps(optimized), roadmap_id),
                )
                cur.execute(
                    """
                    INSERT INTO adaptations(roadmap_id, reason, details_json, created_at)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (roadmap_id, reason, json.dumps(optimized), now),
                )

    def get_quiz_attempts(self, roadmap_id):
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, topic_id, score, total, prior, posterior, created_at
                    FROM quiz_attempts
                    WHERE roadmap_id = %s
                    ORDER BY id ASC
                    """,
                    (roadmap_id,),
                )
                return cur.fetchall()

    # ------------------------------------------------------------------
    # To-dos
    # ------------------------------------------------------------------

    def create_todos_bulk(self, roadmap_id, user_id, todos):
        if not todos:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            with conn.cursor() as cur:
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
                    cur.execute(
                        """
                        INSERT INTO todos(
                            roadmap_id, user_id, week_number, title,
                            due_date, status, created_at, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (roadmap_id, user_id, week_number, title,
                         due_date, status, now, now),
                    )
                    inserted += 1
                return inserted

    def get_todos(self, roadmap_id, user_id=None):
        with self.connection() as conn:
            with conn.cursor() as cur:
                if user_id is None:
                    cur.execute(
                        "SELECT * FROM todos WHERE roadmap_id = %s ORDER BY week_number ASC, id ASC",
                        (roadmap_id,),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM todos WHERE roadmap_id = %s AND user_id = %s ORDER BY week_number ASC, id ASC",
                        (roadmap_id, user_id),
                    )
                rows = cur.fetchall()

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

    def delete_module_todos(self, roadmap_id, user_id):
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM todos
                    WHERE roadmap_id = %s
                      AND user_id = %s
                      AND week_number > 0
                    """,
                    (roadmap_id, user_id),
                )
                return cur.rowcount

    def update_todo_status(self, todo_id, status, user_id=None):
        status = str(status).strip().lower()
        if status not in {"pending", "done", "skipped"}:
            raise ValueError("status must be one of: pending, done, skipped")
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            with conn.cursor() as cur:
                if user_id is None:
                    cur.execute(
                        "UPDATE todos SET status = %s, updated_at = %s WHERE id = %s",
                        (status, now, todo_id),
                    )
                else:
                    cur.execute(
                        "UPDATE todos SET status = %s, updated_at = %s WHERE id = %s AND user_id = %s",
                        (status, now, todo_id, user_id),
                    )
                return cur.rowcount > 0

    def delete_todo(self, todo_id, user_id=None):
        with self.connection() as conn:
            with conn.cursor() as cur:
                if user_id is None:
                    cur.execute("DELETE FROM todos WHERE id = %s", (todo_id,))
                else:
                    cur.execute(
                        "DELETE FROM todos WHERE id = %s AND user_id = %s",
                        (todo_id, user_id),
                    )
                return cur.rowcount > 0

    def get_todo(self, todo_id, user_id=None):
        with self.connection() as conn:
            with conn.cursor() as cur:
                if user_id is None:
                    cur.execute("SELECT * FROM todos WHERE id = %s", (todo_id,))
                else:
                    cur.execute(
                        "SELECT * FROM todos WHERE id = %s AND user_id = %s",
                        (todo_id, user_id),
                    )
                row = cur.fetchone()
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
    # Module attempts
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
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO module_attempts(
                        roadmap_id, user_id, module_index,
                        score, total, success_rate, passed, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (roadmap_id, user_id, module_index,
                     score, total, round(success_rate, 4), int(passed), now),
                )

    def get_module_attempts(self, roadmap_id):
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, module_index, score, total, success_rate, passed, created_at
                    FROM module_attempts
                    WHERE roadmap_id = %s
                    ORDER BY id ASC
                    """,
                    (roadmap_id,),
                )
                return cur.fetchall()

    def get_latest_module_attempts(self, roadmap_id):
        """
        Return {module_index: {score, total, success_rate, passed, created_at}}
        picking only the latest row per module_index.
        """
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT m1.*
                    FROM module_attempts m1
                    INNER JOIN (
                        SELECT module_index, MAX(id) AS max_id
                        FROM module_attempts
                        WHERE roadmap_id = %s
                        GROUP BY module_index
                    ) m2 ON m1.id = m2.max_id
                    WHERE m1.roadmap_id = %s
                    """,
                    (roadmap_id, roadmap_id),
                )
                rows = cur.fetchall()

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
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM roadmaps WHERE id = %s AND user_id = %s",
                    (roadmap_id, user_id),
                )
                return cur.fetchone() is not None
