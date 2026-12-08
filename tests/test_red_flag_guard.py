"""Tests for the deterministic RedFlagGuardProcessor."""

from __future__ import annotations

import httpx
import pytest
from pipecat.frames.frames import TTSSpeakFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection

from voice_assistant.pipeline.red_flag_guard import (
    RED_FLAG_SCRIPT,
    RedFlagGuardProcessor,
    detect_red_flag,
)
from voice_assistant.pms.app import create_pms_app
from voice_assistant.pms.db import db_session
from voice_assistant.tools.boundary import ToolBoundary
from voice_assistant.tools.session import SessionState


def test_detect_red_flag_patterns():
    assert detect_red_flag("I have severe chest pain right now").category == "chest_pain"
    assert detect_red_flag("My dad can't breathe properly").category == "breathing_difficulty"
    assert detect_red_flag("I want to hurt myself").category == "self_harm"
    assert detect_red_flag("I'd like to book an appointment for Tuesday") is None


@pytest.mark.asyncio
async def test_red_flag_guard_bypasses_llm_and_logs_ticket(tmp_path):
    db_path = tmp_path / "pms.sqlite3"
    app = create_pms_app(db_path=db_path)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        session = SessionState(session_id="sess-rf")
        boundary = ToolBoundary(session=session, db_path=db_path, http_client=client)
        guard = RedFlagGuardProcessor(boundary=boundary)

        pushed: list[object] = []

        async def capture_push(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        guard.push_frame = capture_push  # type: ignore[method-assign]

        # 1. Red-flag transcript -> emits TTSSpeakFrame, drops TranscriptionFrame, writes ticket
        rf_frame = TranscriptionFrame(text="I have crushing chest pain", user_id="u1", timestamp="0")
        await guard.process_frame(rf_frame, FrameDirection.DOWNSTREAM)

        assert len(pushed) == 1
        assert isinstance(pushed[0], TTSSpeakFrame)
        assert pushed[0].text == RED_FLAG_SCRIPT

        with db_session(db_path) as conn:
            row = conn.execute(
                "SELECT severity, transcript_excerpt FROM callback_tickets"
            ).fetchone()
            assert row is not None
            assert row["severity"] == "red_flag"
            assert "chest pain" in row["transcript_excerpt"]

        # 2. Clean transcript -> forwarded downstream unchanged
        pushed.clear()
        clean_frame = TranscriptionFrame(text="I need a script renewal", user_id="u1", timestamp="1")
        await guard.process_frame(clean_frame, FrameDirection.DOWNSTREAM)

        assert len(pushed) == 1
        assert pushed[0] is clean_frame
