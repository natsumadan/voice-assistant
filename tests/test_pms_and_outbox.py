"""Tests for the FastAPI Mock PMS, idempotency, fault injection, and OutboxRetryWorker."""

from __future__ import annotations

import httpx
import pytest

from voice_assistant.pms.app import create_pms_app
from voice_assistant.pms.db import db_session
from voice_assistant.pms.outbox_worker import OutboxRetryWorker, enqueue_outbox


@pytest.mark.asyncio
async def test_verify_list_book_and_idempotency(tmp_path):
    db_path = tmp_path / "pms.sqlite3"
    app = create_pms_app(db_path=db_path)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Verify seeded patient Sarah Chen
        v_resp = await client.post(
            "/patients/verify",
            json={"full_name": "Sarah Chen", "dob": "1988-04-12"},
        )
        assert v_resp.status_code == 200
        v_data = v_resp.json()
        assert v_data["verified"] is True
        assert v_data["patient_id"] == "pat_001"

        # List available slots
        slots_resp = await client.get("/slots")
        assert slots_resp.status_code == 200
        slots = slots_resp.json()
        assert len(slots) >= 1
        target_slot_id = slots[0]["appointment_id"]

        # Book with Idempotency-Key
        headers = {"Idempotency-Key": "idem-book-1"}
        b1 = await client.post(
            "/appointments/book",
            json={"patient_id": "pat_001", "appointment_id": target_slot_id, "reason": "Follow-up"},
            headers=headers,
        )
        assert b1.status_code == 200
        assert b1.json()["ok"] is True

        # Replay with same Idempotency-Key succeeds idempotently instead of 409
        b2 = await client.post(
            "/appointments/book",
            json={"patient_id": "pat_001", "appointment_id": target_slot_id, "reason": "Follow-up"},
            headers=headers,
        )
        assert b2.status_code == 200
        assert b2.json() == b1.json()


@pytest.mark.asyncio
async def test_fault_http_500_and_outbox_recovery(tmp_path):
    db_path = tmp_path / "pms.sqlite3"
    app = create_pms_app(db_path=db_path)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Enable http_500 fault
        f_resp = await client.post("/admin/fault", json={"mode": "http_500"})
        assert f_resp.status_code == 200

        # Enqueue a pending write (simulating ToolBoundary fallback during outage)
        enqueue_outbox(
            db_path=db_path,
            idempotency_key="outbox-cb-1",
            operation="callback_ticket",
            payload={
                "session_id": "sess_1",
                "patient_id": None,
                "reason": "Chest pain",
                "severity": "red_flag",
            },
            error="HTTP 500",
        )

        worker = OutboxRetryWorker(db_path=db_path, http_client=client)

        # While fault is active, drain_once should not complete it
        assert await worker.drain_once() == 0

        # Recover PMS
        await client.post("/admin/fault", json={"mode": "none"})
        assert await worker.drain_once() == 1

        with db_session(db_path) as conn:
            outbox_row = conn.execute(
                "SELECT status FROM outbox WHERE idempotency_key = 'outbox-cb-1'"
            ).fetchone()
            ticket_count = conn.execute("SELECT COUNT(*) FROM callback_tickets").fetchone()[0]
            assert outbox_row["status"] == "completed"
            assert ticket_count == 1
