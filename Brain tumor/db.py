"""Database access and authentication helpers for the Brain MRI website.

Configure PostgreSQL with PGHOST, PGPORT, PGDATABASE, PGUSER and PGPASSWORD
environment variables, or put those values in a local .env file beside this
module. Passwords are stored as salted scrypt hashes.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class DatabaseConfigurationError(RuntimeError):
    """Raised when the PostgreSQL connection settings are incomplete."""


class AccountAlreadyExistsError(ValueError):
    """Raised when an account already uses the supplied Gmail address."""


class InvalidCredentialsError(ValueError):
    """Raised when the supplied email or password is incorrect."""


def _load_local_env() -> None:
    """Load simple KEY=VALUE settings from .env without overriding the shell."""
    env_file = PROJECT_DIR / ".env"
    if not env_file.is_file():
        return

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def _connection_settings() -> dict[str, Any]:
    _load_local_env()
    required = ("PGDATABASE", "PGUSER", "PGPASSWORD")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise DatabaseConfigurationError(
            "Missing PostgreSQL settings: " + ", ".join(missing)
        )
    return {
        "host": os.environ.get("PGHOST", "127.0.0.1"),
        "port": int(os.environ.get("PGPORT", "5432")),
        "dbname": os.environ["PGDATABASE"],
        "user": os.environ["PGUSER"],
        "password": os.environ["PGPASSWORD"],
        "connect_timeout": 5,
    }


def get_connection():
    """Open a PostgreSQL connection using psycopg 3."""
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL driver is missing; install psycopg[binary]."
        ) from exc
    return psycopg.connect(**_connection_settings())


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, salt_hex, digest_hex = stored_hash.split("$", 2)
        if algorithm != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.scrypt(
            password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def register_user(name: str, gmail: str, password: str) -> dict[str, Any]:
    name = name.strip()
    gmail = gmail.strip().lower()
    if not name or len(name) > 50:
        raise ValueError("Name must contain 1 to 50 characters.")
    if len(gmail) > 254 or not re.fullmatch(r"[a-z0-9._%+-]+@gmail\.com", gmail):
        raise ValueError("Enter a valid @gmail.com address.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")

    password_hash = _hash_password(password)
    try:
        for _ in range(20):
            name_id = secrets.randbelow(90_000_000) + 10_000_000
            with get_connection() as connection:
                row = connection.execute(
                    """
                    INSERT INTO users_info (name_id, gmail, name, password)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                    RETURNING name_id, gmail, name
                    """,
                    (name_id, gmail, name, password_hash),
                ).fetchone()
            if row:
                return {"name_id": row[0], "gmail": row[1], "name": row[2]}
            with get_connection() as connection:
                exists = connection.execute(
                    "SELECT 1 FROM users_info WHERE gmail = %s", (gmail,)
                ).fetchone()
            if exists:
                raise AccountAlreadyExistsError("An account already uses this Gmail.")
    except AccountAlreadyExistsError:
        raise
    raise RuntimeError("Could not assign a unique account ID. Please try again.")


def authenticate_user(gmail: str, password: str) -> dict[str, Any]:
    gmail = gmail.strip().lower()
    with get_connection() as connection:
        row = connection.execute(
            "SELECT name_id, gmail, name, password FROM users_info WHERE gmail = %s",
            (gmail,),
        ).fetchone()
    if not row or not _verify_password(password, row[3]):
        raise InvalidCredentialsError("Gmail or password is incorrect.")
    return {"name_id": row[0], "gmail": row[1], "name": row[2]}


def get_user(name_id: int) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT name_id, gmail, name FROM users_info WHERE name_id = %s",
            (name_id,),
        ).fetchone()
    if not row:
        return None
    return {"name_id": row[0], "gmail": row[1], "name": row[2]}


def add_history_image(name_id: int, image: Any, ai_prediction: dict[str, Any]) -> str:
    """Save an uploaded image and insert its path and prediction into history."""
    user_dir = UPLOAD_DIR / str(name_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{secrets.token_hex(16)}.png"
    image_path = user_dir / filename
    relative_path = image_path.relative_to(PROJECT_DIR).as_posix()
    try:
        image.convert("RGB").save(image_path, format="PNG", optimize=True)
        from psycopg.types.json import Jsonb

        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO history (user_name_id, image_history, ai_prediction)
                VALUES (%s, %s, %s)
                """,
                (name_id, relative_path, Jsonb(ai_prediction)),
            )
    except Exception:
        image_path.unlink(missing_ok=True)
        raise
    return relative_path


def get_user_history(name_id: int) -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, image_history, img_date, img_time, ai_prediction
            FROM history
            WHERE user_name_id = %s
            ORDER BY img_date DESC, img_time DESC, id DESC
            """,
            (name_id,),
        ).fetchall()
    return [
        {
            "id": row[0],
            "image_history": row[1],
            "img_date": row[2].isoformat(),
            "img_time": row[3].isoformat(),
            "ai_prediction": row[4],
        }
        for row in rows
    ]


def get_history_image_path(name_id: int, history_id: int) -> Path | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT image_history FROM history WHERE id = %s AND user_name_id = %s",
            (history_id, name_id),
        ).fetchone()
    if not row:
        return None
    image_path = (PROJECT_DIR / row[0]).resolve()
    try:
        image_path.relative_to(UPLOAD_DIR.resolve())
    except ValueError:
        return None
    return image_path if image_path.is_file() else None


_sessions: dict[str, int] = {}
_sessions_lock = threading.Lock()


def create_session(name_id: int) -> str:
    token = secrets.token_urlsafe(32)
    with _sessions_lock:
        _sessions[token] = name_id
    return token


def get_session_user(token: str | None) -> int | None:
    if not token:
        return None
    with _sessions_lock:
        return _sessions.get(token)


def delete_session(token: str | None) -> None:
    if token:
        with _sessions_lock:
            _sessions.pop(token, None)
