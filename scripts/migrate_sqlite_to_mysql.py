"""One-time migration script: copy all tables and rows from iala.db (SQLite) to MySQL."""

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from iala.config import settings
from iala.database import Database


TABLES_IN_ORDER = [
    ("users", ["id", "name", "email", "password_hash", "created_at"], "id"),
    ("learning_goals", ["id", "profile_json", "created_at", "user_id"], "id"),
    (
        "roadmaps",
        [
            "id", "goal_id", "source", "original_json", "optimized_json",
            "created_at", "curriculum_json", "user_id", "parent_roadmap_id",
        ],
        "id",
    ),
    ("topic_mastery", ["roadmap_id", "topic_id", "mastery", "updated_at"], None),
    (
        "quiz_attempts",
        [
            "id", "roadmap_id", "topic_id", "score", "total",
            "binomial_json", "prior", "posterior", "created_at",
        ],
        "id",
    ),
    ("adaptations", ["id", "roadmap_id", "reason", "details_json", "created_at"], "id"),
    (
        "todos",
        [
            "id", "roadmap_id", "user_id", "week_number", "title",
            "due_date", "status", "created_at", "updated_at",
        ],
        "id",
    ),
    (
        "module_attempts",
        [
            "id", "roadmap_id", "user_id", "module_index",
            "score", "total", "success_rate", "passed", "created_at",
        ],
        "id",
    ),
]


def main():
    sqlite_path = ROOT / "iala.db"
    if not sqlite_path.exists():
        print(f"SQLite file not found: {sqlite_path}")
        sys.exit(1)

    db = Database(
        host=settings.mysql_host,
        port=settings.mysql_port,
        user=settings.mysql_user,
        password=settings.mysql_password,
        database=settings.mysql_database,
    )
    print(f"Initializing MySQL schema on {db.user}@{db.host}:{db.port}/{db.database}...")
    db.initialize()

    sconn = sqlite3.connect(sqlite_path)
    sconn.row_factory = sqlite3.Row

    with db.connection() as mconn:
        with mconn.cursor() as cur:
            cur.execute("SET FOREIGN_KEY_CHECKS = 0")
            for table, cols, pk_col in TABLES_IN_ORDER:
                col_list = ", ".join(cols)
                placeholders = ", ".join(["%s"] * len(cols))
                rows = sconn.execute(f"SELECT {col_list} FROM {table}").fetchall()
                if rows:
                    values = [tuple(row[c] for c in cols) for row in rows]
                    cur.executemany(
                        f"INSERT IGNORE INTO {table} ({col_list}) VALUES ({placeholders})",
                        values,
                    )
                if pk_col:
                    cur.execute(f"SELECT COALESCE(MAX({pk_col}), 0) + 1 AS next_id FROM {table}")
                    next_id = int(cur.fetchone()["next_id"])
                    cur.execute(f"ALTER TABLE {table} AUTO_INCREMENT = {next_id}")
            cur.execute("SET FOREIGN_KEY_CHECKS = 1")

    print("\nVerification (SQLite vs MySQL row counts):")
    all_match = True
    with db.connection() as mconn:
        with mconn.cursor() as cur:
            for table, _, _ in TABLES_IN_ORDER:
                s_count = sconn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                cur.execute(f"SELECT COUNT(*) AS cnt FROM {table}")
                m_count = int(cur.fetchone()["cnt"])
                status = "OK" if s_count == m_count else "MISMATCH"
                if s_count != m_count:
                    all_match = False
                print(f"  {table:18s} SQLite={s_count:4d}  MySQL={m_count:4d}  [{status}]")

    sconn.close()
    if not all_match:
        sys.exit(2)
    print("\nMigration completed successfully with 100% matching row counts.")


if __name__ == "__main__":
    main()
