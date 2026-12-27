"""
Persistent Database & Auth Layer for Odisha Tourism AI Guide.

Supports:
- PostgreSQL automatically when DATABASE_URL starts with 'postgresql' and psycopg is installed.
- Built-in SQLite (data/processed/odisha_tourism.db) fallback out of the box with zero extra dependencies.

Tables:
- users: registered accounts with salted scrypt password hashes
- sessions: revocable server-side auth sessions (HttpOnly cookie)
- bookings: persistent HITL pending/confirmed/cancelled/expired booking ledger (replaces _PENDING_BOOKINGS)
- itineraries: saved multi-agent trip plans per user
- agent_telemetry: per-request token usage, latency, fallback rate & error monitoring
"""

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import threading
from typing import Any, Dict, List, Optional
import uuid

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = ROOT_DIR / "data" / "processed" / "odisha_tourism.db"

_DB_LOCK = threading.Lock()
_INITIALIZED = False


def get_db_backend() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if url.startswith("postgresql://") or url.startswith("postgres://"):
        try:
            import psycopg  # noqa: F401
            return "postgresql"
        except ImportError:
            print("[DB Notice] DATABASE_URL is PostgreSQL, but 'psycopg' is not installed. Falling back to SQLite.")
    return "sqlite"


def _connect():
    backend = get_db_backend()
    if backend == "postgresql":
        import psycopg
        return backend, psycopg.connect(os.getenv("DATABASE_URL", "").strip(), autocommit=True)
    db_path = Path(os.getenv("SQLITE_DB_PATH", str(DEFAULT_SQLITE_PATH)))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return backend, conn


def _ph(backend: str, count: int) -> str:
    token = "%s" if backend == "postgresql" else "?"
    return ", ".join([token] * count)


def init_db() -> str:
    """Initializes schema idempotently and returns the active backend name."""
    global _INITIALIZED
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL
                )
            """)
            # Safe migration for existing databases created before RBAC
            try:
                if backend == "postgresql":
                    cur.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS role TEXT NOT NULL DEFAULT 'user'")
                else:
                    cur.execute("PRAGMA table_info(users)")
                    existing_cols = {r[1] for r in cur.fetchall()}
                    if "role" not in existing_cols:
                        cur.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
            except Exception as mig_err:
                print(f"[DB Notice] Role column migration skipped ({mig_err}).")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS bookings (
                    confirmation_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    booking_type TEXT NOT NULL,
                    provider_name TEXT NOT NULL,
                    item_summary TEXT NOT NULL,
                    origin TEXT,
                    destination TEXT NOT NULL,
                    check_in TEXT,
                    check_out TEXT,
                    travelers INTEGER NOT NULL,
                    total_inr INTEGER NOT NULL,
                    currency TEXT NOT NULL,
                    is_estimated INTEGER NOT NULL,
                    cancellation_policy TEXT NOT NULL,
                    status TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    confirmed_at TEXT
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS itineraries (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    query TEXT NOT NULL,
                    origin TEXT,
                    destination TEXT,
                    days INTEGER,
                    nights INTEGER,
                    travelers INTEGER,
                    total_inr INTEGER,
                    plan_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS agent_telemetry (
                    id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    route TEXT,
                    agent_mode TEXT,
                    model TEXT,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    latency_ms INTEGER DEFAULT 0,
                    fallback_used INTEGER DEFAULT 0,
                    error_message TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            if backend == "sqlite":
                conn.commit()
            _INITIALIZED = True
            return backend
        finally:
            conn.close()


def _ensure_init() -> None:
    if not _INITIALIZED:
        init_db()


# ------------------------------------------------------------------
# Password Hashing & Auth Helpers (stdlib scrypt — zero extra deps)
# ------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt.encode("utf-8"), n=16384, r=8, p=1)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected_hex = stored_hash.split("$", 1)
    except ValueError:
        return False
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt.encode("utf-8"), n=16384, r=8, p=1)
    return hmac.compare_digest(dk.hex(), expected_hex)


def _row_to_dict(cur, row) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    if isinstance(row, sqlite3.Row):
        return dict(row)
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, row))


def _resolve_role_for_email(email: str, explicit_role: Optional[str] = None) -> str:
    if explicit_role in ("user", "admin"):
        return explicit_role
    raw_admins = os.getenv("ADMIN_EMAILS", "") or os.getenv("ADMIN_EMAIL", "")
    admin_set = {e.strip().lower() for e in raw_admins.split(",") if e.strip()}
    return "admin" if email.strip().lower() in admin_set else "user"


def create_user(email: str, name: str, password: str, role: Optional[str] = None) -> Dict[str, Any]:
    _ensure_init()
    clean_email = email.strip().lower()
    assigned_role = _resolve_role_for_email(clean_email, explicit_role=role)
    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    pw_hash = hash_password(password)
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"INSERT INTO users (id, email, name, password_hash, role, created_at) VALUES ({_ph(backend, 6)})",
                (user_id, clean_email, name.strip(), pw_hash, assigned_role, now_iso),
            )
            if backend == "sqlite":
                conn.commit()
            return {"id": user_id, "email": clean_email, "name": name.strip(), "role": assigned_role, "created_at": now_iso}
        finally:
            conn.close()


def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    _ensure_init()
    clean_email = email.strip().lower()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"SELECT id, email, name, password_hash, role, created_at FROM users WHERE email = {_ph(backend, 1)}",
                (clean_email,),
            )
            row = _row_to_dict(cur, cur.fetchone())
            if not row or not verify_password(password, row["password_hash"]):
                return None
            # Promote existing user automatically if their email is listed in ADMIN_EMAILS
            effective_role = row.get("role") or "user"
            if effective_role != "admin" and _resolve_role_for_email(clean_email) == "admin":
                effective_role = "admin"
                cur.execute(
                    f"UPDATE users SET role = {_ph(backend, 1)} WHERE id = {_ph(backend, 1)}",
                    ("admin", row["id"]),
                )
                if backend == "sqlite":
                    conn.commit()
            return {
                "id": row["id"],
                "email": row["email"],
                "name": row["name"],
                "role": effective_role,
                "created_at": row["created_at"],
            }
        finally:
            conn.close()


def create_session(user_id: str, ttl_hours: int = 24 * 7) -> Dict[str, Any]:
    _ensure_init()
    session_id = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    expires_at = (now + timedelta(hours=ttl_hours)).isoformat()
    now_iso = now.isoformat()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"INSERT INTO sessions (id, user_id, expires_at, revoked_at, created_at) VALUES ({_ph(backend, 5)})",
                (session_id, user_id, expires_at, None, now_iso),
            )
            if backend == "sqlite":
                conn.commit()
            return {"session_id": session_id, "user_id": user_id, "expires_at": expires_at}
        finally:
            conn.close()


def get_session_user(session_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not session_id:
        return None
    _ensure_init()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"""
                SELECT u.id, u.email, u.name, u.role, s.expires_at, s.revoked_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.id = {_ph(backend, 1)}
                """,
                (session_id,),
            )
            row = _row_to_dict(cur, cur.fetchone())
            if not row or row.get("revoked_at"):
                return None
            if datetime.fromisoformat(row["expires_at"]) < datetime.now(timezone.utc):
                return None
            return {
                "id": row["id"],
                "email": row["email"],
                "name": row["name"],
                "role": row.get("role") or "user",
            }
        finally:
            conn.close()


def revoke_session(session_id: Optional[str]) -> None:
    if not session_id:
        return
    _ensure_init()
    now_iso = datetime.now(timezone.utc).isoformat()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"UPDATE sessions SET revoked_at = {_ph(backend, 1)} WHERE id = {_ph(backend, 1)}",
                (now_iso, session_id),
            )
            if backend == "sqlite":
                conn.commit()
        finally:
            conn.close()


# ------------------------------------------------------------------
# Persistent Bookings Ledger (replaces in-memory _PENDING_BOOKINGS)
# ------------------------------------------------------------------

def save_pending_booking(data: Dict[str, Any], user_id: Optional[str] = None) -> None:
    _ensure_init()
    now_iso = datetime.now(timezone.utc).isoformat()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO bookings (
                    confirmation_id, user_id, booking_type, provider_name, item_summary,
                    origin, destination, check_in, check_out, travelers, total_inr,
                    currency, is_estimated, cancellation_policy, status, expires_at, created_at
                ) VALUES ({_ph(backend, 17)})
                """,
                (
                    data["confirmation_id"],
                    user_id,
                    data["booking_type"],
                    data["provider_name"],
                    data["item_summary"],
                    data.get("origin"),
                    data["destination"],
                    data.get("check_in").isoformat() if data.get("check_in") else None,
                    data.get("check_out").isoformat() if data.get("check_out") else None,
                    int(data["travelers"]),
                    int(data["total_inr"]),
                    data.get("currency", "INR"),
                    1 if data.get("is_estimated", True) else 0,
                    data.get("cancellation_policy", ""),
                    "pending_confirmation",
                    data["expires_at"].isoformat() if isinstance(data["expires_at"], datetime) else str(data["expires_at"]),
                    now_iso,
                ),
            )
            if backend == "sqlite":
                conn.commit()
        finally:
            conn.close()


def get_booking(confirmation_id: str) -> Optional[Dict[str, Any]]:
    _ensure_init()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(f"SELECT * FROM bookings WHERE confirmation_id = {_ph(backend, 1)}", (confirmation_id,))
            return _row_to_dict(cur, cur.fetchone())
        finally:
            conn.close()


def update_booking_status(confirmation_id: str, status: str, user_id: Optional[str] = None) -> None:
    _ensure_init()
    now_iso = datetime.now(timezone.utc).isoformat()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            if status == "confirmed":
                if user_id:
                    cur.execute(
                        f"UPDATE bookings SET status = {_ph(backend, 1)}, confirmed_at = {_ph(backend, 1)}, user_id = {_ph(backend, 1)} WHERE confirmation_id = {_ph(backend, 1)}",
                        (status, now_iso, user_id, confirmation_id),
                    )
                else:
                    cur.execute(
                        f"UPDATE bookings SET status = {_ph(backend, 1)}, confirmed_at = {_ph(backend, 1)} WHERE confirmation_id = {_ph(backend, 1)}",
                        (status, now_iso, confirmation_id),
                    )
            else:
                cur.execute(
                    f"UPDATE bookings SET status = {_ph(backend, 1)} WHERE confirmation_id = {_ph(backend, 1)}",
                    (status, confirmation_id),
                )
            if backend == "sqlite":
                conn.commit()
        finally:
            conn.close()


def list_bookings(user_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    _ensure_init()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            if user_id:
                cur.execute(
                    f"SELECT * FROM bookings WHERE user_id = {_ph(backend, 1)} ORDER BY created_at DESC LIMIT {_ph(backend, 1)}",
                    (user_id, limit),
                )
            else:
                cur.execute(
                    f"SELECT * FROM bookings ORDER BY created_at DESC LIMIT {_ph(backend, 1)}",
                    (limit,),
                )
            rows = cur.fetchall()
            return [_row_to_dict(cur, r) for r in rows]
        finally:
            conn.close()


# ------------------------------------------------------------------
# Saved Itineraries & Agent Observability Telemetry
# ------------------------------------------------------------------

def save_itinerary(
    query: str,
    origin: Optional[str],
    destination: Optional[str],
    days: Optional[int],
    nights: Optional[int],
    travelers: Optional[int],
    total_inr: Optional[int],
    plan_payload: Dict[str, Any],
    user_id: Optional[str] = None,
) -> str:
    _ensure_init()
    itinerary_id = f"itin_{uuid.uuid4().hex[:12]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO itineraries (
                    id, user_id, query, origin, destination, days, nights, travelers, total_inr, plan_json, created_at
                ) VALUES ({_ph(backend, 11)})
                """,
                (
                    itinerary_id,
                    user_id,
                    query,
                    origin,
                    destination,
                    days,
                    nights,
                    travelers,
                    total_inr,
                    json.dumps(plan_payload, ensure_ascii=False, default=str),
                    now_iso,
                ),
            )
            if backend == "sqlite":
                conn.commit()
            return itinerary_id
        finally:
            conn.close()


def record_telemetry(
    query: str,
    route: str = "",
    agent_mode: str = "",
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_ms: int = 0,
    fallback_used: bool = False,
    error_message: str = "",
) -> None:
    _ensure_init()
    tid = f"tel_{uuid.uuid4().hex[:12]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    total_tokens = int(prompt_tokens) + int(completion_tokens)
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO agent_telemetry (
                    id, query, route, agent_mode, model, prompt_tokens, completion_tokens,
                    total_tokens, latency_ms, fallback_used, error_message, created_at
                ) VALUES ({_ph(backend, 12)})
                """,
                (
                    tid,
                    query[:300],
                    route,
                    agent_mode,
                    model,
                    int(prompt_tokens),
                    int(completion_tokens),
                    total_tokens,
                    int(latency_ms),
                    1 if fallback_used else 0,
                    (error_message or "")[:400],
                    now_iso,
                ),
            )
            if backend == "sqlite":
                conn.commit()
        finally:
            conn.close()


def get_telemetry_summary(limit: int = 50) -> Dict[str, Any]:
    _ensure_init()
    with _DB_LOCK:
        backend, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"SELECT * FROM agent_telemetry ORDER BY created_at DESC LIMIT {_ph(backend, 1)}",
                (limit,),
            )
            rows = [_row_to_dict(cur, r) for r in cur.fetchall()]
            total = len(rows)
            fallbacks = sum(1 for r in rows if r and r.get("fallback_used"))
            avg_latency = round(sum((r.get("latency_ms") or 0) for r in rows if r) / total, 1) if total else 0.0
            avg_tokens = round(sum((r.get("total_tokens") or 0) for r in rows if r) / total, 1) if total else 0.0
            return {
                "db_backend": backend,
                "total_requests": total,
                "fallback_count": fallbacks,
                "fallback_rate_pct": round((fallbacks / total) * 100.0, 1) if total else 0.0,
                "avg_latency_ms": avg_latency,
                "avg_total_tokens": avg_tokens,
                "recent": rows[:15],
            }
        finally:
            conn.close()
