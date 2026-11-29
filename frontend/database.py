"""SQLite Database and Secure Authentication for FreshCheck AI.

Provides persistent storage for user accounts, salted PBKDF2 password hashing,
and user-specific food freshness evaluation history.
"""

import hashlib
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "freshcheck.db"


def get_db_connection() -> sqlite3.Connection:
    """Establish connection to SQLite database, ensuring directory exists."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize database schema if tables do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Users table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    # Food analysis history table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            food_category TEXT NOT NULL,
            prediction_result TEXT NOT NULL,
            confidence REAL NOT NULL,
            image_filename TEXT,
            notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """
    )

    conn.commit()
    conn.close()


def _hash_password(password: str, salt: str) -> str:
    """Generate salted PBKDF2-HMAC-SHA256 hash."""
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100000,
    ).hex()


def register_user(name: str, email: str, password: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Register a new user with salted hashed credentials."""
    init_db()
    clean_name = name.strip()
    clean_email = email.strip().lower()

    if not clean_name or not clean_email or not password:
        return False, "All registration fields are required.", None

    salt = secrets.token_hex(16)
    pwd_hash = _hash_password(password, salt)

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (name, email, password_hash, salt) VALUES (?, ?, ?, ?)",
            (clean_name, clean_email, pwd_hash, salt),
        )
        conn.commit()
        user_id = cursor.lastrowid
        user = {
            "id": user_id,
            "name": clean_name,
            "email": clean_email,
        }
        return True, "Account registered successfully.", user
    except sqlite3.IntegrityError:
        return False, "An account with this email address already exists.", None
    finally:
        conn.close()


def authenticate_user(email: str, password: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Authenticate user against salted PBKDF2 credentials."""
    init_db()
    clean_email = email.strip().lower()

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, name, email, password_hash, salt FROM users WHERE email = ?",
        (clean_email,),
    )
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return False, "Invalid email address or password.", None

    expected_hash = _hash_password(password, row["salt"])
    if secrets.compare_digest(row["password_hash"], expected_hash):
        user = {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
        }
        return True, "Login successful.", user
    return False, "Invalid email address or password.", None


def add_history_record(
    user_id: int,
    food_category: str,
    prediction_result: str,
    confidence: float,
    image_filename: Optional[str] = None,
    notes: Optional[str] = None,
) -> int:
    """Store a food analysis evaluation record in SQLite."""
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO analysis_history
            (user_id, food_category, prediction_result, confidence, image_filename, notes)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, food_category, prediction_result, float(confidence), image_filename, notes),
    )
    conn.commit()
    record_id = cursor.lastrowid
    conn.close()
    return record_id


def get_user_history(
    user_id: int,
    food_category: Optional[str] = None,
    freshness_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve history records for a specific user with optional filters."""
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM analysis_history WHERE user_id = ?"
    params: List[Any] = [user_id]

    if food_category and food_category != "All Categories":
        query += " AND food_category = ?"
        params.append(food_category)

    if freshness_filter and freshness_filter != "All Results":
        query += " AND prediction_result = ?"
        params.append(freshness_filter)

    query += " ORDER BY created_at DESC"

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    return [
        {
            "id": row["id"],
            "user_id": row["user_id"],
            "food_category": row["food_category"],
            "prediction_result": row["prediction_result"],
            "confidence": row["confidence"],
            "image_filename": row["image_filename"],
            "notes": row["notes"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def delete_history_record(record_id: int, user_id: int) -> bool:
    """Delete an individual history record owned by the user."""
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM analysis_history WHERE id = ? AND user_id = ?",
        (record_id, user_id),
    )
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    return affected > 0


def clear_user_history(user_id: int) -> bool:
    """Delete all history records for a specific user."""
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM analysis_history WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()
    return True


def get_user_stats(user_id: int) -> Dict[str, Any]:
    """Calculate summary statistics for a user's previous scans."""
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT COUNT(*) as total FROM analysis_history WHERE user_id = ?",
        (user_id,),
    )
    total = cursor.fetchone()["total"]

    cursor.execute(
        "SELECT COUNT(*) as fresh FROM analysis_history WHERE user_id = ? AND prediction_result = 'Fresh'",
        (user_id,),
    )
    fresh = cursor.fetchone()["fresh"]

    cursor.execute(
        "SELECT COUNT(*) as spoiled FROM analysis_history WHERE user_id = ? AND prediction_result = 'Spoiled'",
        (user_id,),
    )
    spoiled = cursor.fetchone()["spoiled"]

    conn.close()

    return {
        "total": total,
        "fresh": fresh,
        "spoiled": spoiled,
    }


# Auto-initialize database on import
init_db()
