"""Deterministic red-flag guard intercepting emergency transcripts before the LLM."""

from __future__ import annotations

import re
from dataclasses import dataclass

from loguru import logger
from pipecat.frames.frames import Frame, TTSSpeakFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_assistant.telemetry.langsmith_tracer import SessionTracer
from voice_assistant.tools.boundary import ToolBoundary

RED_FLAG_SCRIPT = (
    "If you are experiencing a medical emergency, chest pain, severe trouble breathing, "
    "or thoughts of self-harm, please hang up and call triple zero, 000, immediately, "
    "or go to your nearest emergency department. I have also logged an urgent callback "
    "ticket for our clinic team right away."
)

_RED_FLAG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "chest_pain",
        re.compile(
            r"\b(chest\s+pain|chest\s+tightness|pressure\s+in\s+my\s+chest|heart\s+attack|crushing\s+pain)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "breathing_difficulty",
        re.compile(
            r"\b(can'?t\s+breathe|cannot\s+breathe|shortness\s+of\s+breath|struggling\s+to\s+breathe|difficulty\s+breathing|trouble\s+breathing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "self_harm",
        re.compile(
            r"\b(kill\s+myself|end\s+my\s+life|suicid(e|al)|self[- ]?harm|hurt\s+myself|want\s+to\s+die)\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass(frozen=True)
class RedFlagMatch:
    """Matched red-flag category and excerpt."""

    category: str
    matched_text: str


def detect_red_flag(text: str) -> RedFlagMatch | None:
    """Deterministically check transcript text for red-flag emergency phrases."""
    for category, pattern in _RED_FLAG_PATTERNS:
        m = pattern.search(text)
        if m:
            return RedFlagMatch(category=category, matched_text=m.group(0))
    return None


class RedFlagGuardProcessor(FrameProcessor):
    """Intercepts TranscriptionFrames matching red flags, logs a callback ticket, and speaks 000 script."""

    def __init__(
        self,
        *,
        boundary: ToolBoundary,
        tracer: SessionTracer | None = None,
        script: str = RED_FLAG_SCRIPT,
    ) -> None:
        super().__init__()
        self._boundary = boundary
        self._tracer = tracer or boundary._tracer
        self._script = script

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, TranscriptionFrame):
            match = detect_red_flag(frame.text)
            if match is not None:
                logger.warning(
                    f"Red-flag triggered ({match.category}): {frame.text!r}"
                )
                with self._tracer.trace_stage(
                    "guard.red_flag",
                    category=match.category,
                    matched=match.matched_text,
                ):
                    await self._boundary.escalate_red_flag(
                        reason=f"Deterministic red-flag guard: {match.category}",
                        transcript_excerpt=frame.text,
                        severity="red_flag",
                    )

                # Bypass Context Aggregator + LLM: speak fixed 000 script directly via TTS
                await self.push_frame(TTSSpeakFrame(text=self._script, append_to_context=False), direction)
                return

        await self.push_frame(frame, direction)
