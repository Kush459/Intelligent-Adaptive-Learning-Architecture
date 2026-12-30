from dataclasses import dataclass, field
import os


@dataclass(frozen=True)
class Settings:
    database_path: str = os.getenv("IALA_DATABASE_PATH", "iala.db")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_timeout_seconds: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300"))
    risk_thresholds: dict[str, float] = field(default_factory=lambda: {
        "low": float(os.getenv("IALA_LOW_RISK_THRESHOLD", "0.80")),
        "moderate": float(os.getenv("IALA_MODERATE_RISK_THRESHOLD", "0.60")),
        "high": float(os.getenv("IALA_HIGH_RISK_THRESHOLD", "0.40")),
    })


settings = Settings()
