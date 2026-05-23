"""
SQLite-backed metadata store mapping FAISS index IDs to clip metadata.

Each row corresponds to one FAISS vector index:
    faiss_id → {clip_id, video_path, start_time, end_time, duration,
                 start_frame, end_frame, keyframes, extra JSON}
"""

from __future__ import annotations
import json
import sqlite3
from pathlib import Path


_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS clips (
    faiss_id    INTEGER PRIMARY KEY,
    clip_id     INTEGER NOT NULL,
    video_path  TEXT NOT NULL,
    start_time  REAL NOT NULL,
    end_time    REAL NOT NULL,
    duration    REAL NOT NULL,
    start_frame INTEGER NOT NULL,
    end_frame   INTEGER NOT NULL,
    keyframes   TEXT,        -- JSON list of frame indices
    extra       TEXT         -- JSON blob for any additional metadata
);
CREATE INDEX IF NOT EXISTS idx_video ON clips(video_path);
"""


class MetadataStore:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.executescript(_CREATE_SQL)
        self._conn.commit()
        self._counter = self._get_next_id()

    def _get_next_id(self) -> int:
        row = self._conn.execute("SELECT MAX(faiss_id) FROM clips").fetchone()
        return (row[0] or -1) + 1

    def add_clip(
        self,
        clip_id: int,
        video_path: str,
        start_time: float,
        end_time: float,
        duration: float,
        start_frame: int,
        end_frame: int,
        keyframes: list[int] | None = None,
        extra: dict | None = None,
    ) -> int:
        """
        Insert a clip record and return its FAISS index ID.
        Call this in the same order as FAISSIndex.add() so IDs stay aligned.
        """
        fid = self._counter
        self._conn.execute(
            """
            INSERT INTO clips
            (faiss_id, clip_id, video_path, start_time, end_time,
             duration, start_frame, end_frame, keyframes, extra)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fid, clip_id, video_path, start_time, end_time,
                duration, start_frame, end_frame,
                json.dumps(keyframes or []),
                json.dumps(extra or {}),
            ),
        )
        self._conn.commit()
        self._counter += 1
        return fid

    def get(self, faiss_id: int) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM clips WHERE faiss_id=?", (faiss_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def get_many(self, faiss_ids: list[int]) -> list[dict | None]:
        placeholders = ",".join("?" * len(faiss_ids))
        rows = self._conn.execute(
            f"SELECT * FROM clips WHERE faiss_id IN ({placeholders})",
            faiss_ids,
        ).fetchall()
        id_to_row = {r[0]: self._row_to_dict(r) for r in rows}
        return [id_to_row.get(fid) for fid in faiss_ids]

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]

    def all_clips(self) -> list[dict]:
        rows = self._conn.execute("SELECT * FROM clips ORDER BY faiss_id").fetchall()
        return [self._row_to_dict(r) for r in rows]

    def _row_to_dict(self, row) -> dict:
        cols = [
            "faiss_id", "clip_id", "video_path", "start_time", "end_time",
            "duration", "start_frame", "end_frame", "keyframes", "extra"
        ]
        d = dict(zip(cols, row))
        d["keyframes"] = json.loads(d["keyframes"] or "[]")
        d["extra"] = json.loads(d["extra"] or "{}")
        return d

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
