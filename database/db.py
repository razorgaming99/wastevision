"""WasteVision - Database layer menggunakan SQLite.

Menyediakan fungsi untuk membuat tabel, menyimpan, membaca,
dan menghapus riwayat deteksi serta detail bounding box.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "storage" / "wastevision.db"

# Lock sederhana agar tidak ada race-condition saat multi-thread Streamlit
_lock = threading.Lock()


def get_db_path() -> Path:
    """Return path database, pastikan folder storage ada."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return DB_PATH


@contextmanager
def get_connection() -> Generator[sqlite3.Connection, None, None]:
    """Context manager yang membuka dan menutup koneksi SQLite secara aman."""
    conn = sqlite3.connect(str(get_db_path()), check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row  # baris bisa diakses dengan nama kolom
    conn.execute("PRAGMA journal_mode=WAL")  # mode WAL agar lebih aman concurrent
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Buat tabel jika belum ada. Dipanggil sekali saat startup."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS detection_history (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                filename        TEXT    NOT NULL,
                created_at      TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
                total_objects   INTEGER NOT NULL DEFAULT 0,
                unique_classes  INTEGER NOT NULL DEFAULT 0,
                avg_confidence  REAL    NOT NULL DEFAULT 0.0,
                image_path      TEXT,
                result_path     TEXT
            );

            CREATE TABLE IF NOT EXISTS detection_details (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_id    INTEGER NOT NULL
                                    REFERENCES detection_history(id)
                                    ON DELETE CASCADE,
                class_name      TEXT    NOT NULL,
                confidence      REAL    NOT NULL,
                x1              REAL    NOT NULL,
                y1              REAL    NOT NULL,
                x2              REAL    NOT NULL,
                y2              REAL    NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_detail_detection
                ON detection_details(detection_id);
            """
        )


# ─────────────────────────── WRITE ───────────────────────────


def save_detection(
    filename: str,
    total_objects: int,
    unique_classes: int,
    avg_confidence: float,
    detections: List[Dict[str, Any]],
    image_path: Optional[str] = None,
    result_path: Optional[str] = None,
) -> int:
    """Simpan satu hasil deteksi beserta detail bounding box-nya.

    Args:
        filename: nama file gambar asli.
        total_objects: jumlah objek terdeteksi.
        unique_classes: jumlah kelas unik.
        avg_confidence: rata-rata confidence (0–1).
        detections: list dict dengan kunci class_name, confidence, x1, y1, x2, y2.
        image_path: path file gambar yang sudah disimpan (opsional).
        result_path: path file gambar hasil anotasi (opsional).

    Returns:
        ID baris yang baru dibuat di tabel detection_history.
    """
    with _lock:
        with get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO detection_history
                    (filename, total_objects, unique_classes, avg_confidence,
                     image_path, result_path)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    total_objects,
                    unique_classes,
                    round(float(avg_confidence), 6),
                    image_path,
                    result_path,
                ),
            )
            detection_id = cur.lastrowid

            if detections:
                conn.executemany(
                    """
                    INSERT INTO detection_details
                        (detection_id, class_name, confidence, x1, y1, x2, y2)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            detection_id,
                            d["class_name"],
                            round(float(d["confidence"]), 6),
                            round(float(d["x1"]), 2),
                            round(float(d["y1"]), 2),
                            round(float(d["x2"]), 2),
                            round(float(d["y2"]), 2),
                        )
                        for d in detections
                    ],
                )
            return detection_id


# ─────────────────────────── READ ────────────────────────────


def get_all_history(limit: int = 500) -> List[sqlite3.Row]:
    """Ambil semua riwayat, urut dari terbaru."""
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT * FROM detection_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()


def get_history_by_id(detection_id: int) -> Optional[sqlite3.Row]:
    """Ambil satu baris riwayat berdasarkan ID."""
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM detection_history WHERE id = ?", (detection_id,)
        ).fetchone()


def get_details_by_detection(detection_id: int) -> List[sqlite3.Row]:
    """Ambil semua bounding box untuk satu deteksi."""
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT * FROM detection_details
            WHERE detection_id = ?
            ORDER BY confidence DESC
            """,
            (detection_id,),
        ).fetchall()


def get_dashboard_stats() -> Dict[str, Any]:
    """Statistik agregat untuk halaman Dashboard."""
    with get_connection() as conn:
        total_checks = conn.execute(
            "SELECT COUNT(*) FROM detection_history"
        ).fetchone()[0]

        total_objects = conn.execute(
            "SELECT COALESCE(SUM(total_objects), 0) FROM detection_history"
        ).fetchone()[0]

        top_class_row = conn.execute(
            """
            SELECT class_name, COUNT(*) AS cnt
            FROM detection_details
            GROUP BY class_name
            ORDER BY cnt DESC
            LIMIT 1
            """
        ).fetchone()
        top_class = top_class_row["class_name"] if top_class_row else "-"

        class_distribution = conn.execute(
            """
            SELECT class_name, COUNT(*) AS cnt
            FROM detection_details
            GROUP BY class_name
            ORDER BY cnt DESC
            """
        ).fetchall()

        recent = conn.execute(
            """
            SELECT * FROM detection_history
            ORDER BY id DESC
            LIMIT 5
            """
        ).fetchall()

        avg_conf_overall = conn.execute(
            "SELECT COALESCE(AVG(avg_confidence), 0) FROM detection_history"
        ).fetchone()[0]

    return {
        "total_checks": total_checks,
        "total_objects": total_objects,
        "top_class": top_class,
        "class_distribution": [dict(r) for r in class_distribution],
        "recent": [dict(r) for r in recent],
        "avg_conf_overall": avg_conf_overall,
    }


def get_analytics_data() -> Dict[str, Any]:
    """Data analitik untuk halaman Analytics."""
    with get_connection() as conn:
        # Distribusi per kelas
        per_class = conn.execute(
            """
            SELECT class_name, COUNT(*) AS total
            FROM detection_details
            GROUP BY class_name
            ORDER BY total DESC
            """
        ).fetchall()

        # Deteksi per hari (30 hari terakhir)
        per_day = conn.execute(
            """
            SELECT DATE(created_at) AS day, COUNT(*) AS checks,
                   SUM(total_objects) AS objects
            FROM detection_history
            WHERE created_at >= DATE('now', '-30 days')
            GROUP BY day
            ORDER BY day
            """
        ).fetchall()

        # Rata-rata confidence per kelas
        avg_conf_per_class = conn.execute(
            """
            SELECT class_name, AVG(confidence) AS avg_conf
            FROM detection_details
            GROUP BY class_name
            ORDER BY avg_conf DESC
            """
        ).fetchall()

        # Total riwayat
        total = conn.execute(
            "SELECT COUNT(*) FROM detection_history"
        ).fetchone()[0]

    return {
        "per_class": [dict(r) for r in per_class],
        "per_day": [dict(r) for r in per_day],
        "avg_conf_per_class": [dict(r) for r in avg_conf_per_class],
        "total": total,
    }


# ─────────────────────────── DELETE ──────────────────────────


def delete_detection(detection_id: int) -> bool:
    """Hapus riwayat beserta detail-nya (cascade via FK).

    Returns:
        True jika berhasil menghapus setidaknya satu baris.
    """
    with _lock:
        with get_connection() as conn:
            cur = conn.execute(
                "DELETE FROM detection_history WHERE id = ?", (detection_id,)
            )
            return cur.rowcount > 0


def delete_all_history() -> int:
    """Hapus semua riwayat. Returns jumlah baris terhapus."""
    with _lock:
        with get_connection() as conn:
            cur = conn.execute("DELETE FROM detection_history")
            return cur.rowcount
