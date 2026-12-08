"""LangSmith APAC tracing and per-stage latency telemetry."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from loguru import logger

APAC_LANGSMITH_ENDPOINT = "https://au.api.smith.langchain.com"


@dataclass
class StageEvent:
    """Recorded latency and metadata for a single pipeline stage or tool call."""

    stage: str
    duration_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class SessionTracer:
    """Collects per-stage latencies (STT/LLM/TTS/tool) and ships spans to LangSmith APAC."""

    def __init__(self, session_id: str, project_name: str | None = None) -> None:
        self.session_id = session_id
        self.project_name = project_name or os.getenv("LANGSMITH_PROJECT", "voice-assistant-gp")
        self.events: list[StageEvent] = []
        self._client = None

        api_key = os.getenv("LANGSMITH_API_KEY")
        if api_key:
            endpoint = os.getenv("LANGSMITH_ENDPOINT", APAC_LANGSMITH_ENDPOINT)
            try:
                from langsmith import Client

                self._client = Client(api_url=endpoint, api_key=api_key)
            except Exception as exc:
                logger.warning(f"LangSmith client disabled: {exc}")

    @contextmanager
    def trace_stage(self, stage: str, **metadata: Any) -> Iterator[dict[str, Any]]:
        """Measure wall-clock latency for a pipeline stage or tool call."""
        start = time.perf_counter()
        extra: dict[str, Any] = dict(metadata)
        error_msg: str | None = None
        try:
            yield extra
        except Exception as exc:
            error_msg = str(exc)
            raise
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self.events.append(StageEvent(stage=stage, duration_ms=duration_ms, metadata=extra))
            logger.debug(f"[{self.session_id}] stage={stage} latency_ms={duration_ms} meta={extra}")
            if self._client is not None:
                self._emit_langsmith_run(stage, duration_ms, extra, error_msg)

    def _emit_langsmith_run(
        self,
        stage: str,
        duration_ms: float,
        metadata: dict[str, Any],
        error: str | None,
    ) -> None:
        try:
            import datetime as dt
            import uuid

            now = dt.datetime.now(dt.timezone.utc)
            start_time = now - dt.timedelta(milliseconds=duration_ms)
            self._client.create_run(
                id=uuid.uuid4(),
                name=f"voice_agent.{stage}",
                run_type="tool" if stage.startswith("tool.") else "chain",
                inputs={"session_id": self.session_id, **metadata},
                outputs={"duration_ms": duration_ms} if error is None else None,
                error=error,
                start_time=start_time,
                end_time=now,
                project_name=self.project_name,
            )
        except Exception as exc:
            logger.debug(f"LangSmith create_run skipped: {exc}")
