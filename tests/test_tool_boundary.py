"""Tests for ToolBoundary verification enforcement and resilience."""

from __future__ import annotations

import httpx
import pytest

from voice_assistant.pms.app import create_pms_app
from voice_assistant.pms.db import db_session
from voice_assistant.tools.boundary import ToolBoundary
from voice_assistant.tools.session import SessionState


@pytest.mark.asyncio
async def test_tool_boundary_blocks_writes_until_verified(tmp_path):
    db_path = tmp_path / "pms.sqlite3"
    app = create_pms_app(db_path=db_path)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        session = SessionState(session_id="sess-verify")
        boundary = ToolBoundary(session=session, db_path=db_path, http_client=client)

        # Unverified write must be rejected
        blocked_book = await boundary.book_slot(appointment_id="apt_101")
        assert blocked_book["ok"] is False
        assert blocked_book["error"] == "verification_required"

        blocked_resched = await boundary.reschedule_slot(
            current_appointment_id="apt_100",
            new_appointment_id="apt_101",
        )
        assert blocked_resched["ok"] is False
        assert blocked_resched["error"] == "verification_required"

        # Verify caller
        verified = await boundary.verify_patient(full_name="Sarah Chen", dob="1988-04-12")
        assert verified["verified"] is True
        assert session.verified is True

        # Now booking succeeds
        booked = await boundary.book_slot(appointment_id="apt_101", reason="Checkup")
        assert booked["ok"] is True
        assert booked["status"] == "booked"


@pytest.mark.asyncio
async def test_tool_boundary_handles_duplicate_retry_and_outbox(tmp_path):
    db_path = tmp_path / "pms.sqlite3"
    app = create_pms_app(db_path=db_path)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        session = SessionState(session_id="sess-fault", verified=True, patient_id="pat_001")
        boundary = ToolBoundary(session=session, db_path=db_path, http_client=client)

        # duplicate_retry: 1st POST returns 503 after write, 2nd POST replays idempotently
        await client.post("/admin/fault", json={"mode": "duplicate_retry"})
        res = await boundary.book_slot(appointment_id="apt_102", reason="Sore throat")
        assert res["ok"] is True
        assert res["appointment_id"] == "apt_102"

        # http_500: queues into outbox
        await client.post("/admin/fault", json={"mode": "http_500"})
        queued = await boundary.book_slot(appointment_id="apt_103", reason="Prescription")
        assert queued["ok"] is True
        assert queued["queued"] is True

        with db_session(db_path) as conn:
            pending = conn.execute(
                "SELECT COUNT(*) FROM outbox WHERE status = 'pending'"
            ).fetchone()[0]
            assert pending == 1
