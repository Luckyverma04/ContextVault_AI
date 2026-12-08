"""Central configuration. Every setting can be overridden with an environment variable
(or a `.env` file in the repo root); see `.env.example`."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(REPO_ROOT / ".env")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_path(name: str, default: Path) -> Path:
    return Path(_env(name, str(default))).expanduser()


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{name} must be true or false, got {raw!r}.")


# Where chunks and embeddings are stored. "file" (joblib index + JSON manifest) is the default.
STORAGE_BACKENDS = ("file", "postgres")


@dataclass(frozen=True)
class Settings:
    # Ollama
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "bge-m3"
    llm_model: str = "llama3.2"
    request_timeout: float = 120.0
    embed_batch_size: int = 32
    embed_concurrency: int = 4

    # Cloud / local inference configuration
    gemini_api_key: Optional[str] = field(default=None, repr=False)
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallback_model: str = "gemini-3.1-flash-lite"
    gemini_flash_fallback_chain: str = "gemini-3.1-flash-lite"
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_embed_dim: int = 1024  # must match the PostgreSQL vector(1024) column
    llm_provider: str = "auto"    # auto | gemini | ollama  (text generation)
    embed_provider: str = "ollama"  # ollama | gemini (fixed per index; never falls back per request)
    llm_temperature: float = 0.15
    llm_max_output_tokens: int = 2048
    daily_limit: int = 20         # non-admin rolling 24h limit (0 = unlimited)

    # Whisper (language=None means auto-detect; task is "transcribe" or "translate")
    whisper_model: str = "medium"
    whisper_language: Optional[str] = None
    whisper_task: str = "transcribe"

    # Chunking
    chunk_target_seconds: float = 45.0
    chunk_overlap_seconds: float = 10.0

    # Retrieval
    top_k: int = 6
    min_score: float = 0.30

    # Semantic answer cache. A cache hit is valid only while the owner's knowledge
    # fingerprint is unchanged.
    semantic_cache_enabled: bool = False
    semantic_cache_threshold: float = 0.96
    semantic_cache_ttl_seconds: int = 86400

    # Text chunking for documents (PDF / DOCX / TXT); sizes are in characters (~500-600 tokens)
    chunk_target_chars: int = 2000
    chunk_overlap_chars: int = 250

    # Ingestion safety limits (per root file; see app/ingestion/safety.py)
    max_nesting_depth: int = 3
    max_files_per_root: int = 200
    max_expanded_bytes: int = 2 * 1024**3
    max_compression_ratio: float = 100.0
    max_file_bytes: int = 512 * 1024**2

    # Paths (defaults keep the legacy folder names at the repo root)
    videos_dir: Path = REPO_ROOT / "videos"
    audios_dir: Path = REPO_ROOT / "audios"
    transcripts_dir: Path = REPO_ROOT / "jsons"
    index_path: Path = REPO_ROOT / "index.joblib"
    # None = keep the manifest next to the index (index.joblib -> index.manifest.json)
    manifest_path: Optional[Path] = None
    # Whisper transcripts of uploaded audio/video, one JSON per file content (named by SHA-256).
    # None = `cache/transcripts` next to the index. Deliberately NOT the legacy `jsons/` folder:
    # `embed` indexes every JSON there, which would index uploaded media twice.
    transcript_cache_path: Optional[Path] = None

    # Storage backend (Phase 3). "file" keeps the Joblib index + JSON manifest and is the default;
    # "postgres" selects PostgreSQL + pgvector. `database_url` is a secret: it is excluded from repr.
    storage_backend: str = "file"
    object_storage_backend: str = "local"
    object_storage_path: Path = REPO_ROOT / "uploads"
    s3_endpoint_url: Optional[str] = field(default=None, repr=False)
    s3_bucket: Optional[str] = None
    s3_region: str = "us-east-1"
    s3_access_key_id: Optional[str] = field(default=None, repr=False)
    s3_secret_access_key: Optional[str] = field(default=None, repr=False)
    s3_prefix: str = "contextvault"
    database_url: Optional[str] = field(default=None, repr=False)
    db_pool_size: int = 5            # 0 = no pooling (NullPool), e.g. behind an external pooler
    db_max_overflow: int = 10
    db_pool_timeout: float = 30.0    # seconds to wait for a free connection
    db_pool_recycle: int = 1800      # seconds; recycle connections older than this
    db_pool_pre_ping: bool = True    # test connections before use (Neon suspends idle compute)
    db_connect_timeout: int = 10     # seconds to wait when opening a connection
    db_echo: bool = False            # log every SQL statement (debugging only)

    # Authentication. The secret is mandatory when authentication is enabled and is never repr'd.
    auth_jwt_secret: Optional[str] = field(default=None, repr=False)
    auth_access_ttl_seconds: int = 900
    auth_max_login_failures: int = 5
    auth_lock_seconds: int = 300

    @property
    def use_postgres(self) -> bool:
        return self.storage_backend == "postgres"

    @property
    def manifest_file(self) -> Path:
        return self.manifest_path or self.index_path.with_suffix(".manifest.json")

    @property
    def transcript_cache_dir(self) -> Path:
        return self.transcript_cache_path or (self.index_path.parent / "cache" / "transcripts")


def get_settings() -> Settings:
    """Read settings from the environment (called fresh so tests can override it)."""
    language = os.getenv("WHISPER_LANGUAGE", "").strip() or None
    storage_backend = _env("STORAGE_BACKEND", Settings.storage_backend).strip().lower()
    if storage_backend not in STORAGE_BACKENDS:
        raise ValueError(
            f"STORAGE_BACKEND must be one of {', '.join(STORAGE_BACKENDS)}; got {storage_backend!r}."
        )
    database_url = os.getenv("DATABASE_URL", "").strip() or None
    if storage_backend == "postgres" and not database_url:
        raise ValueError("STORAGE_BACKEND=postgres requires DATABASE_URL to be set (see docs/DATABASE_SETUP.md).")
    raw_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip() or None
    gemini_api_key = raw_key or _runtime_cloud_api_key
    llm_provider = _env("LLM_PROVIDER", Settings.llm_provider).strip().lower()
    if llm_provider not in ("auto", "gemini", "ollama"):
        raise ValueError(f"LLM_PROVIDER must be auto, gemini or ollama; got {llm_provider!r}.")
    embed_provider = _env("EMBED_PROVIDER", Settings.embed_provider).strip().lower()
    if embed_provider not in ("auto", "gemini", "ollama"):
        raise ValueError(f"EMBED_PROVIDER must be auto, gemini or ollama; got {embed_provider!r}.")
    if embed_provider == "auto":
        embed_provider = "gemini" if gemini_api_key else "ollama"
    if "gemini" in (llm_provider, embed_provider) and not gemini_api_key:
        raise ValueError("LLM_PROVIDER/EMBED_PROVIDER=gemini requires GEMINI_API_KEY to be set.")
    gemini_embed_model = _env("GEMINI_EMBED_MODEL", Settings.gemini_embed_model)
    # The stored embedding model name guards against mixing vector spaces in one index.
    embed_model = gemini_embed_model if embed_provider == "gemini" else _env("EMBED_MODEL", Settings.embed_model)
    return Settings(
        gemini_api_key=gemini_api_key,
        gemini_model=_env("GEMINI_MODEL", Settings.gemini_model),
        gemini_fallback_model=_env("GEMINI_FALLBACK_MODEL", Settings.gemini_fallback_model),
        gemini_flash_fallback_chain=_env("GEMINI_FLASH_FALLBACK_CHAIN", Settings.gemini_flash_fallback_chain),
        gemini_embed_model=gemini_embed_model,
        gemini_embed_dim=int(_env("GEMINI_EMBED_DIM", str(Settings.gemini_embed_dim))),
        llm_provider=llm_provider,
        embed_provider=embed_provider,
        llm_temperature=float(_env("LLM_TEMPERATURE", str(Settings.llm_temperature))),
        llm_max_output_tokens=int(_env("LLM_MAX_OUTPUT_TOKENS", str(Settings.llm_max_output_tokens))),
        daily_limit=max(0, int(_env("DAILY_LIMIT", str(Settings.daily_limit)))),
        ollama_url=_env("OLLAMA_URL", Settings.ollama_url).rstrip("/"),
        embed_model=embed_model,
        llm_model=_env("LLM_MODEL", Settings.llm_model),
        request_timeout=float(_env("REQUEST_TIMEOUT", str(Settings.request_timeout))),
        embed_batch_size=int(_env("EMBED_BATCH_SIZE", str(Settings.embed_batch_size))),
        embed_concurrency=max(1, int(_env("EMBED_CONCURRENCY", str(Settings.embed_concurrency)))),
        whisper_model=_env("WHISPER_MODEL", Settings.whisper_model),
        whisper_language=language,
        whisper_task=_env("WHISPER_TASK", Settings.whisper_task),
        chunk_target_seconds=float(_env("CHUNK_TARGET_SECONDS", str(Settings.chunk_target_seconds))),
        chunk_overlap_seconds=float(_env("CHUNK_OVERLAP_SECONDS", str(Settings.chunk_overlap_seconds))),
        chunk_target_chars=int(_env("CHUNK_TARGET_CHARS", str(Settings.chunk_target_chars))),
        chunk_overlap_chars=int(_env("CHUNK_OVERLAP_CHARS", str(Settings.chunk_overlap_chars))),
        max_nesting_depth=int(_env("MAX_NESTING_DEPTH", str(Settings.max_nesting_depth))),
        max_files_per_root=int(_env("MAX_FILES_PER_ROOT", str(Settings.max_files_per_root))),
        max_expanded_bytes=int(_env("MAX_EXPANDED_BYTES", str(Settings.max_expanded_bytes))),
        max_compression_ratio=float(_env("MAX_COMPRESSION_RATIO", str(Settings.max_compression_ratio))),
        max_file_bytes=int(_env("MAX_FILE_BYTES", str(Settings.max_file_bytes))),
        top_k=int(_env("TOP_K", str(Settings.top_k))),
        min_score=float(_env("MIN_SCORE", str(Settings.min_score))),
        semantic_cache_enabled=_env_bool("SEMANTIC_CACHE_ENABLED", Settings.semantic_cache_enabled),
        semantic_cache_threshold=float(_env("SEMANTIC_CACHE_THRESHOLD", str(Settings.semantic_cache_threshold))),
        semantic_cache_ttl_seconds=int(_env("SEMANTIC_CACHE_TTL_SECONDS", str(Settings.semantic_cache_ttl_seconds))),
        storage_backend=storage_backend,
        object_storage_backend=_env("OBJECT_STORAGE_BACKEND", Settings.object_storage_backend).strip().lower(),
        object_storage_path=_env_path("OBJECT_STORAGE_PATH", Settings.object_storage_path),
        s3_endpoint_url=os.getenv("S3_ENDPOINT_URL", "").strip() or None,
        s3_bucket=os.getenv("S3_BUCKET", "").strip() or None,
        s3_region=_env("S3_REGION", Settings.s3_region),
        s3_access_key_id=os.getenv("S3_ACCESS_KEY_ID", "").strip() or None,
        s3_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY", "").strip() or None,
        s3_prefix=_env("S3_PREFIX", Settings.s3_prefix).strip("/"),
        database_url=database_url,
        db_pool_size=int(_env("DB_POOL_SIZE", str(Settings.db_pool_size))),
        db_max_overflow=int(_env("DB_MAX_OVERFLOW", str(Settings.db_max_overflow))),
        db_pool_timeout=float(_env("DB_POOL_TIMEOUT", str(Settings.db_pool_timeout))),
        db_pool_recycle=int(_env("DB_POOL_RECYCLE", str(Settings.db_pool_recycle))),
        db_pool_pre_ping=_env_bool("DB_POOL_PRE_PING", Settings.db_pool_pre_ping),
        db_connect_timeout=int(_env("DB_CONNECT_TIMEOUT", str(Settings.db_connect_timeout))),
        db_echo=_env_bool("DB_ECHO", Settings.db_echo),
        auth_jwt_secret=os.getenv("AUTH_JWT_SECRET", "").strip() or None,
        auth_access_ttl_seconds=int(_env("AUTH_ACCESS_TTL_SECONDS", str(Settings.auth_access_ttl_seconds))),
        auth_max_login_failures=int(_env("AUTH_MAX_LOGIN_FAILURES", str(Settings.auth_max_login_failures))),
        auth_lock_seconds=int(_env("AUTH_LOCK_SECONDS", str(Settings.auth_lock_seconds))),
        videos_dir=_env_path("VIDEOS_DIR", Settings.videos_dir),
        audios_dir=_env_path("AUDIOS_DIR", Settings.audios_dir),
        transcripts_dir=_env_path("TRANSCRIPTS_DIR", Settings.transcripts_dir),
        index_path=_env_path("INDEX_PATH", Settings.index_path),
        manifest_path=Path(os.environ["MANIFEST_PATH"]).expanduser() if os.getenv("MANIFEST_PATH") else None,
        transcript_cache_path=(
            Path(os.environ["TRANSCRIPT_CACHE_DIR"]).expanduser() if os.getenv("TRANSCRIPT_CACHE_DIR") else None
        ),
    )


_runtime_cloud_api_key: Optional[str] = None
_runtime_provider_vault: Optional[dict] = None

PROVIDER_SLOTS: dict[str, dict[str, str]] = {
    "cloud_primary": {
        "label": "Turbo Cloud Slot A",
        "role_badge": "Upload & Ingestion Only (Protected Quota)",
        "description": "Upload & Ingestion Only — Protected high-context document, media & initial Study Kit engine",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "default_model": "gemini-3.8-flash",
    },
    "fast_edge": {
        "label": "Fast Edge Engine",
        "role_badge": "Primary Live Interview, Audio & Q&A Engine",
        "description": "Primary Live Engine — Ultra-fast interactive Q&A, AI Interviewer, JD Questions & audio STT",
        "default_base_url": "https://api.groq.com/openai/v1",
        "default_model": "openai/gpt-oss-20b",
    },
    "backup_router": {
        "label": "Backup Cloud Router",
        "role_badge": "Multi-Model Interactive Backup",
        "description": "Multi-model resilient backup routing pool for interactive queries",
        "default_base_url": "https://openrouter.ai/api/v1",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
    },
    "deep_neural": {
        "label": "Deep Neural Engine",
        "role_badge": "Deep Technical Reasoning Backup",
        "description": "Deep-reasoning & cost-efficient technical interview backup",
        "default_base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
    },
    "local_vault": {
        "label": "Local Vault Engine",
        "role_badge": "Automatic Zero-Downtime Backup Engine (Local / Cloud Key)",
        "description": "Automatic Zero-Downtime Backup — Keyless local runtime or encrypted cloud key endpoint",
        "default_base_url": "http://localhost:11434/v1",
        "default_model": "qwen2.5:7b",
    },
}


def default_provider_vault(settings: Settings | None = None) -> dict:
    """Build default white-labeled provider vault structure preserving single-key `.env` compat."""
    cloud_key = ((settings.gemini_api_key if settings is not None else _runtime_cloud_api_key) or "").strip()
    providers: dict[str, dict] = {}
    for pid, meta in PROVIDER_SLOTS.items():
        model = meta["default_model"]
        base_url = meta["default_base_url"]
        if settings and pid == "cloud_primary":
            model = settings.gemini_model or model
        elif settings and pid == "local_vault":
            raw_url = (settings.ollama_url or "").strip().rstrip("/")
            if raw_url and raw_url != "http://localhost:11434":
                base_url = raw_url
            raw_model = (settings.llm_model or "").strip()
            if raw_model and raw_model != "llama3.2":
                model = raw_model
        keys = [{"id": f"{pid}:0", "label": f"{meta['label']} Key #1", "api_key": cloud_key, "enabled": True}] if (pid == "cloud_primary" and cloud_key) else []
        providers[pid] = {
            "id": pid,
            "label": meta["label"],
            "role_badge": meta["role_badge"],
            "description": meta["description"],
            "enabled": True if (pid in {"cloud_primary", "local_vault"} or keys) else False,
            "base_url": base_url,
            "model": model,
            "keys": keys,
        }
    return {
        "providers": providers,
        "auto_failover": True,
        "allow_video_default": False,
    }


def _normalize_vault_payload(raw: object, settings: Settings | None = None) -> dict:
    base = default_provider_vault(settings)
    if not isinstance(raw, dict):
        return base
    raw_providers = raw.get("providers") if isinstance(raw.get("providers"), dict) else {}
    for pid, meta in PROVIDER_SLOTS.items():
        slot = base["providers"][pid]
        incoming = raw_providers.get(pid)
        if not isinstance(incoming, dict):
            continue
        if "enabled" in incoming:
            slot["enabled"] = bool(incoming["enabled"])
        if isinstance(incoming.get("model"), str) and incoming["model"].strip():
            slot["model"] = incoming["model"].strip()[:120]
        if isinstance(incoming.get("base_url"), str) and incoming["base_url"].strip():
            slot["base_url"] = incoming["base_url"].strip().rstrip("/")[:240]
        raw_keys = incoming.get("keys")
        if isinstance(raw_keys, list):
            cleaned_keys: list[dict] = []
            for idx, entry in enumerate(raw_keys[:10]):
                if not isinstance(entry, dict):
                    continue
                api_val = str(entry.get("api_key") or "").strip()
                if not api_val or any(ch in api_val for ch in "\r\n\x00"):
                    continue
                cleaned_keys.append({
                    "id": f"{pid}:{len(cleaned_keys)}",
                    "label": str(entry.get("label") or f"{meta['label']} Key #{len(cleaned_keys) + 1}").strip()[:48],
                    "api_key": api_val,
                    "enabled": bool(entry.get("enabled", True)),
                })
            slot["keys"] = cleaned_keys
    # Backfill `.env`/settings key into cloud_primary if vault had zero keys for it.
    env_key = ((settings.gemini_api_key if settings is not None else _runtime_cloud_api_key) or "").strip()
    if env_key and not base["providers"]["cloud_primary"]["keys"]:
        base["providers"]["cloud_primary"]["keys"] = [{
            "id": "cloud_primary:0",
            "label": "Turbo Cloud Slot A Key #1",
            "api_key": env_key,
            "enabled": True,
        }]
        base["providers"]["cloud_primary"]["enabled"] = True
    base["auto_failover"] = bool(raw.get("auto_failover", True))
    base["allow_video_default"] = bool(raw.get("allow_video_default", False))
    return base


def get_runtime_provider_vault(settings: Settings | None = None) -> dict:
    """Return the active in-memory provider vault, normalized against `settings`."""
    return _normalize_vault_payload(_runtime_provider_vault, settings)


def load_provider_vault(session=None, settings: Settings | None = None) -> dict:
    """Load and decrypt multi-provider vault from PostgreSQL or in-memory cache."""
    import json
    if session is not None and hasattr(session, "get"):
        try:
            raw = get_db_setting(session, "provider_vault")
            if raw:
                parsed = json.loads(raw)
                normalized = _normalize_vault_payload(parsed, settings)
                global _runtime_provider_vault
                _runtime_provider_vault = normalized
                return normalized
        except Exception:
            pass
    return get_runtime_provider_vault(settings)


def save_provider_vault(
    session,
    vault: dict,
    *,
    actor_user_id=None,
    env_path: Path | None = None,
    settings: Settings | None = None,
) -> dict:
    """Encrypt & persist the multi-provider vault to PostgreSQL and sync runtime primary key."""
    import json
    global _runtime_provider_vault
    normalized = _normalize_vault_payload(vault, settings)
    _runtime_provider_vault = normalized
    if session is not None and hasattr(session, "get") and hasattr(session, "add"):
        set_db_setting(session, "provider_vault", json.dumps(normalized), actor_user_id=actor_user_id)
        set_db_setting(session, "auto_failover", "1" if normalized["auto_failover"] else "0", actor_user_id=actor_user_id)
        set_db_setting(
            session,
            "allow_video_default",
            "1" if normalized["allow_video_default"] else "0",
            actor_user_id=actor_user_id,
        )
    primary_keys = [
        k["api_key"]
        for k in normalized["providers"]["cloud_primary"]["keys"]
        if k.get("enabled", True) and k.get("api_key")
    ]
    if primary_keys:
        persist_cloud_api_key(primary_keys[0], env_path=env_path, session=session, actor_user_id=actor_user_id)
    elif normalized["providers"]["cloud_primary"]["keys"] == [] and _runtime_cloud_api_key:
        # Admin explicitly removed all cloud_primary keys.
        persist_cloud_api_key(None, env_path=env_path, session=session, actor_user_id=actor_user_id)
    return normalized


def set_runtime_cloud_api_key(api_key: str | None) -> str | None:
    """Update the process-wide in-memory fallback API key hydrated from PostgreSQL."""
    global _runtime_cloud_api_key
    cleaned = (api_key or "").strip() or None
    _runtime_cloud_api_key = cleaned
    return cleaned


def masked_api_key(api_key: str | None) -> tuple[str, str | None]:
    """Return a display-safe key status string and last-4 characters."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        return "Not Configured", None
    last4 = cleaned[-4:] if len(cleaned) >= 4 else cleaned
    return f"Configured ••••{last4}", last4


def get_db_setting(session, key: str) -> str | None:
    """Read and decrypt one `SystemSetting` row by key."""
    from app.db.models import SystemSetting
    from app.secrets import decrypt

    row = session.get(SystemSetting, key)
    if row is None or not row.encrypted_value:
        return None
    return decrypt(row.encrypted_value) or None


def set_db_setting(session, key: str, value: str | None, *, actor_user_id=None) -> None:
    """Encrypt and upsert (or delete when empty) one `SystemSetting` row."""
    from app.db.models import SystemSetting
    from app.secrets import encrypt

    row = session.get(SystemSetting, key)
    cleaned = (value or "").strip()
    if not cleaned:
        if row is not None:
            session.delete(row)
        return
    cipher = encrypt(cleaned) or ""
    if row is None:
        session.add(SystemSetting(key=key, encrypted_value=cipher, updated_by=actor_user_id))
    else:
        row.encrypted_value = cipher
        row.updated_by = actor_user_id


def is_vault_persisted(session=None) -> bool:
    """Return True when an encrypted key or provider vault exists in PostgreSQL `system_settings`."""
    if session is None or not hasattr(session, "get"):
        return False
    try:
        from app.db.models import SystemSetting

        for k in ("provider_vault", "cloud_api_key"):
            row = session.get(SystemSetting, k)
            if row is not None and bool(getattr(row, "encrypted_value", "")):
                return True
    except Exception:
        return False
    return False


def sync_runtime_settings_from_db(session) -> None:
    """Load persisted encrypted Cloud API key & multi-provider vault from PostgreSQL on startup/reload."""
    if session is None or not hasattr(session, "get"):
        return
    try:
        stored_key = get_db_setting(session, "cloud_api_key")
        vault = load_provider_vault(session)
        if not stored_key:
            primary_keys = ((vault.get("providers") or {}).get("cloud_primary") or {}).get("keys") or []
            stored_key = next(
                (str(k.get("api_key") or "").strip() for k in primary_keys if k.get("enabled", True) and k.get("api_key")),
                None,
            )
        if stored_key:
            set_runtime_cloud_api_key(stored_key)
            if not (os.getenv("GEMINI_API_KEY") or "").strip():
                os.environ["GEMINI_API_KEY"] = stored_key
    except Exception:
        pass


def persist_cloud_api_key(
    api_key: str | None,
    env_path: Path | None = None,
    *,
    session=None,
    actor_user_id=None,
) -> str | None:
    """Update the Cloud AI API key in-memory, encrypt into DB when available, and sync `.env`."""
    cleaned = (api_key or "").strip() or None
    if cleaned and any(char in cleaned for char in "\r\n\x00"):
        raise ValueError("Cloud AI API key contains invalid control characters.")
    set_runtime_cloud_api_key(cleaned)
    encoded = "'" + cleaned.replace("\\", "\\\\").replace("'", "\\'") + "'" if cleaned else ""
    if cleaned is None:
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GOOGLE_API_KEY", None)
    else:
        os.environ["GEMINI_API_KEY"] = cleaned

    if session is not None and hasattr(session, "get") and hasattr(session, "add"):
        try:
            set_db_setting(session, "cloud_api_key", cleaned, actor_user_id=actor_user_id)
        except Exception:
            pass

    target = env_path or (REPO_ROOT / ".env")
    try:
        existing_lines: list[str] = []
        if target.exists():
            existing_lines = target.read_text(encoding="utf-8").splitlines()

        updated_lines: list[str] = []
        wrote_key = False
        for line in existing_lines:
            stripped = line.strip()
            if stripped.startswith("GEMINI_API_KEY=") or stripped.startswith("GOOGLE_API_KEY="):
                if stripped.startswith("GEMINI_API_KEY=") and cleaned is not None and not wrote_key:
                    updated_lines.append(f"GEMINI_API_KEY={encoded}")
                    wrote_key = True
                continue
            updated_lines.append(line)

        if cleaned is not None and not wrote_key:
            updated_lines.append(f"GEMINI_API_KEY={encoded}")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(updated_lines) + ("\n" if updated_lines else ""), encoding="utf-8")
    except OSError:
        # Read-only container filesystems rely on encrypted DB persistence + runtime memory.
        pass
    return cleaned
