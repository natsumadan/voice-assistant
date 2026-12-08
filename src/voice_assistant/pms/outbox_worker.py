"""Outbox retry worker that drains queued PMS writes when the PMS recovers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from voice_assistant.pms.db import DEFAULT_DB_PATH, db_session, init_db

OPERATION_ENDPOINTS = {
    "book_slot": "/appointments/book",
    "reschedule_slot": "/appointments/reschedule",
    "callback_ticket": "/callbacks",
}


def enqueue_outbox(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    idempotency_key: str,
    operation: str,
    payload: dict[str, Any],
    error: str | None = None,
) -> None:
    """Persist a failed PMS write into the SQLite outbox table for later replay."""
    init_db(db_path)
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO outbox (idempotency_key, operation, payload_json, status, attempts, last_error)
            VALUES (?, ?, ?, 'pending', 0, ?)
            ON CONFLICT(idempotency_key) DO UPDATE SET
                last_error = excluded.last_error,
                updated_at = datetime('now')
            """,
            (idempotency_key, operation, json.dumps(payload), error),
        )


class OutboxRetryWorker:
    """Polls the SQLite outbox table and replays pending writes idempotently."""

    def __init__(
        self,
        *,
        db_path: str | Path = DEFAULT_DB_PATH,
        pms_base_url: str = "http://127.0.0.1:8000",
        poll_interval_secs: float = 2.0,
        max_attempts: int = 10,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._db_path = Path(db_path)
        self._pms_base_url = pms_base_url.rstrip("/")
        self._poll_interval_secs = poll_interval_secs
        self._max_attempts = max_attempts
        self._external_client = http_client
        self._stop_event = asyncio.Event()

    async def drain_once(self) -> int:
        """Attempt one pass over all pending outbox items. Returns count completed."""
        init_db(self._db_path)
        with db_session(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, idempotency_key, operation, payload_json, attempts
                FROM outbox
                WHERE status = 'pending'
                ORDER BY id ASC
                """
            ).fetchall()

        if not rows:
            return 0

        completed = 0
        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            base_url=self._pms_base_url,
            timeout=5.0,
        )

        try:
            for row in rows:
                endpoint = OPERATION_ENDPOINTS.get(row["operation"])
                if not endpoint:
                    self._mark_failed(row["id"], row["attempts"] + 1, f"Unknown operation: {row['operation']}")
                    continue

                payload = json.loads(row["payload_json"])
                try:
                    resp = await client.post(
                        endpoint,
                        json=payload,
                        headers={"Idempotency-Key": row["idempotency_key"]},
                    )
                    if resp.status_code < 400:
                        self._mark_completed(row["id"], row["attempts"] + 1)
                        completed += 1
                    elif 400 <= resp.status_code < 500 and resp.status_code != 429:
                        self._mark_failed(
                            row["id"],
                            row["attempts"] + 1,
                            f"HTTP {resp.status_code}: {resp.text}",
                        )
                    else:
                        self._record_retry(
                            row["id"],
                            row["attempts"] + 1,
                            f"HTTP {resp.status_code}: {resp.text}",
                        )
                except Exception as exc:
                    self._record_retry(row["id"], row["attempts"] + 1, str(exc))
        finally:
            if own_client:
                await client.aclose()

        return completed

    def _mark_completed(self, row_id: int, attempts: int) -> None:
        with db_session(self._db_path) as conn:
            conn.execute(
                """
                UPDATE outbox
                SET status = 'completed', attempts = ?, last_error = NULL, updated_at = datetime('now')
                WHERE id = ?
                """,
                (attempts, row_id),
            )

    def _mark_failed(self, row_id: int, attempts: int, error: str) -> None:
        with db_session(self._db_path) as conn:
            conn.execute(
                """
                UPDATE outbox
                SET status = 'failed', attempts = ?, last_error = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (attempts, error, row_id),
            )

    def _record_retry(self, row_id: int, attempts: int, error: str) -> None:
        status = "failed" if attempts >= self._max_attempts else "pending"
        with db_session(self._db_path) as conn:
            conn.execute(
                """
                UPDATE outbox
                SET status = ?, attempts = ?, last_error = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (status, attempts, error, row_id),
            )

    async def run(self) -> None:
        """Run the outbox polling loop until stop() is called."""
        logger.info("OutboxRetryWorker started")
        while not self._stop_event.is_set():
            try:
                drained = await self.drain_once()
                if drained:
                    logger.info(f"OutboxRetryWorker drained {drained} pending write(s)")
            except Exception as exc:
                logger.warning(f"OutboxRetryWorker error: {exc}")
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._poll_interval_secs)
            except asyncio.TimeoutError:
                continue

    def stop(self) -> None:
        """Signal the worker loop to exit."""
        self._stop_event.set()
