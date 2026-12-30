from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv


# Load local environment file if present (OS env vars take precedence).
_ROOT = Path(__file__).resolve().parent.parent
if (_ROOT / ".env").exists():
    load_dotenv(_ROOT / ".env")
elif (_ROOT / "cred.env").exists():
    load_dotenv(_ROOT / "cred.env")


@dataclass(frozen=True)
class Settings:
    mysql_host: str = os.getenv("MYSQL_HOST", "127.0.0.1")
    mysql_port: int = int(os.getenv("MYSQL_PORT", "3306"))
    mysql_user: str = os.getenv("MYSQL_USER", "iala_user")
    mysql_password: str = os.getenv("MYSQL_PASSWORD", "")
    mysql_database: str = os.getenv("MYSQL_DATABASE", "iala")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_timeout_seconds: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300"))
    risk_thresholds: dict[str, float] = field(default_factory=lambda: {
        "low": float(os.getenv("IALA_LOW_RISK_THRESHOLD", "0.80")),
        "moderate": float(os.getenv("IALA_MODERATE_RISK_THRESHOLD", "0.60")),
        "high": float(os.getenv("IALA_HIGH_RISK_THRESHOLD", "0.40")),
    })


settings = Settings()
