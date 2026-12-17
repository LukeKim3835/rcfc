"""Photos and an event log, in SQLite (stdlib ``sqlite3``) plus JPEG files.

Layout under ``<data_dir>``::

    app/rcfc.sqlite3     photos and events tables
    photos/<file>.jpg    the images

Events (stops with their measured latency, finds, faults, captures) are kept for the
evaluation in Milestone 9; ``rcfc.app.runtime`` writes them.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  REAL    NOT NULL,      -- unix time, s
    filename    TEXT    NOT NULL UNIQUE,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    trigger     TEXT    NOT NULL,      -- manual | find
    camera      TEXT    NOT NULL,      -- camera name, e.g. sim-wrist, webcam-0
    simulated   INTEGER NOT NULL,      -- 1 if the image is a simulation render
    confidence  REAL,                  -- detection confidence, if a cat was detected
    bbox        TEXT                   -- JSON [x1, y1, x2, y2] in pixels, if detected
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  REAL    NOT NULL,
    kind        TEXT    NOT NULL,
    data        TEXT    NOT NULL       -- JSON
);
"""


@dataclass(frozen=True)
class Photo:
    id: int
    created_at: float
    filename: str
    width: int
    height: int
    trigger: str
    camera: str
    simulated: bool
    confidence: float | None = None
    bbox: tuple[float, float, float, float] | None = None

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["bbox"] = list(self.bbox) if self.bbox is not None else None
        return out


class Store:
    """Thread-safe: one connection guarded by a lock (the app writes rarely)."""

    def __init__(self, data_dir: Path) -> None:
        self.photo_dir = data_dir / "photos"
        self.photo_dir.mkdir(parents=True, exist_ok=True)
        db_path = data_dir / "app" / "rcfc.sqlite3"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- photos ---------------------------------------------------------------------------

    def add_photo(
        self,
        jpeg: bytes,
        *,
        width: int,
        height: int,
        trigger: str,
        camera: str,
        simulated: bool,
        confidence: float | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        created_at: float | None = None,
    ) -> Photo:
        created = time.time() if created_at is None else created_at
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(created))
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO photos (created_at, filename, width, height, trigger, camera,"
                " simulated, confidence, bbox) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    created,
                    f"pending-{time.monotonic_ns()}",
                    width,
                    height,
                    trigger,
                    camera,
                    int(simulated),
                    confidence,
                    json.dumps([round(v, 1) for v in bbox]) if bbox is not None else None,
                ),
            )
            photo_id = int(cur.lastrowid or 0)
            filename = f"{stamp}-{photo_id:05d}.jpg"
            path = self.photo_dir / filename
            try:
                path.write_bytes(jpeg)
                self._db.execute(
                    "UPDATE photos SET filename = ? WHERE id = ?", (filename, photo_id)
                )
                self._db.commit()
            except Exception:
                self._db.rollback()
                path.unlink(missing_ok=True)
                raise
        photo = self.get_photo(photo_id)
        assert photo is not None
        return photo

    def get_photo(self, photo_id: int) -> Photo | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()
        return _photo(row) if row is not None else None

    def list_photos(self, limit: int = 100, before_id: int | None = None) -> list[Photo]:
        query = "SELECT * FROM photos"
        params: list[Any] = []
        if before_id is not None:
            query += " WHERE id < ?"
            params.append(before_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._db.execute(query, params).fetchall()
        return [_photo(r) for r in rows]

    def count_photos(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM photos").fetchone()[0])

    def photo_path(self, photo: Photo) -> Path:
        return self.photo_dir / photo.filename

    def delete_photo(self, photo_id: int) -> bool:
        photo = self.get_photo(photo_id)
        if photo is None:
            return False
        with self._lock:
            self._db.execute("DELETE FROM photos WHERE id = ?", (photo_id,))
            self._db.commit()
        self.photo_path(photo).unlink(missing_ok=True)
        return True

    # -- events ---------------------------------------------------------------------------

    def add_event(self, kind: str, data: dict[str, Any], created_at: float | None = None) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO events (created_at, kind, data) VALUES (?, ?, ?)",
                (time.time() if created_at is None else created_at, kind, json.dumps(data)),
            )
            self._db.commit()

    def list_events(self, kind: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        query = "SELECT * FROM events"
        params: list[Any] = []
        if kind is not None:
            query += " WHERE kind = ?"
            params.append(kind)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._db.execute(query, params).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "kind": r["kind"],
                "data": json.loads(r["data"]),
            }
            for r in rows
        ]


def _photo(row: sqlite3.Row) -> Photo:
    bbox = json.loads(row["bbox"]) if row["bbox"] else None
    return Photo(
        id=row["id"],
        created_at=row["created_at"],
        filename=row["filename"],
        width=row["width"],
        height=row["height"],
        trigger=row["trigger"],
        camera=row["camera"],
        simulated=bool(row["simulated"]),
        confidence=row["confidence"],
        bbox=tuple(bbox) if bbox else None,
    )
