"""Tool boundary enforcing session.verified == True before any PMS write."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import httpx
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.services.llm_service import FunctionCallParams

from voice_assistant.pms.db import DEFAULT_DB_PATH
from voice_assistant.pms.outbox_worker import enqueue_outbox
from voice_assistant.telemetry.langsmith_tracer import SessionTracer
from voice_assistant.tools.session import SessionState


class ToolBoundary:
    """Executes PMS tools with verification enforcement, idempotency, and outbox fallback."""

    def __init__(
        self,
        *,
        session: SessionState,
        pms_base_url: str = "http://127.0.0.1:8000",
        db_path: str | Path = DEFAULT_DB_PATH,
        tracer: SessionTracer | None = None,
        http_client: httpx.AsyncClient | None = None,
        request_timeout_secs: float = 3.0,
    ) -> None:
        self.session = session
        self._pms_base_url = pms_base_url.rstrip("/")
        self._db_path = Path(db_path)
        self._tracer = tracer or SessionTracer(session.session_id)
        self._external_client = http_client
        self._timeout = request_timeout_secs

    def _get_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._external_client is not None:
            return self._external_client, False
        return httpx.AsyncClient(base_url=self._pms_base_url, timeout=self._timeout), True

    async def verify_patient(
        self,
        full_name: str,
        dob: str,
        medicare_last4: str | None = None,
    ) -> dict[str, Any]:
        """Verify patient identity against the PMS and update session.verified."""
        with self._tracer.trace_stage("tool.verify_patient", full_name=full_name):
            client, own = self._get_client()
            try:
                resp = await client.post(
                    "/patients/verify",
                    json={
                        "full_name": full_name,
                        "dob": dob,
                        "medicare_last4": medicare_last4,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                return {"ok": False, "verified": False, "message": f"PMS unavailable: {exc}"}
            finally:
                if own:
                    await client.aclose()

            if data.get("verified"):
                self.session.verified = True
                self.session.patient_id = data.get("patient_id")
                self.session.patient_name = data.get("patient_name")
                self.session.dob = dob
            return data

    async def list_slots(self, doctor_name: str | None = None) -> dict[str, Any]:
        """List available appointment slots."""
        with self._tracer.trace_stage("tool.list_slots", doctor_name=doctor_name):
            client, own = self._get_client()
            try:
                params = {"doctor_name": doctor_name} if doctor_name else None
                resp = await client.get("/slots", params=params)
                resp.raise_for_status()
                return {"ok": True, "slots": resp.json()}
            except Exception as exc:
                return {"ok": False, "slots": [], "message": f"PMS unavailable: {exc}"}
            finally:
                if own:
                    await client.aclose()

    async def book_slot(
        self,
        appointment_id: str,
        reason: str = "General consultation",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Book an available slot. Requires session.verified == True."""
        if not self.session.verified or not self.session.patient_id:
            return {
                "ok": False,
                "error": "verification_required",
                "message": "Patient identity must be verified before booking an appointment.",
            }

        idem_key = idempotency_key or f"book_{self.session.session_id}_{appointment_id}_{uuid.uuid4().hex[:8]}"
        payload = {
            "patient_id": self.session.patient_id,
            "appointment_id": appointment_id,
            "reason": reason,
        }

        with self._tracer.trace_stage("tool.book_slot", appointment_id=appointment_id):
            return await self._write_with_outbox(
                endpoint="/appointments/book",
                operation="book_slot",
                payload=payload,
                idempotency_key=idem_key,
            )

    async def reschedule_slot(
        self,
        current_appointment_id: str,
        new_appointment_id: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Reschedule an existing appointment. Requires session.verified == True."""
        if not self.session.verified or not self.session.patient_id:
            return {
                "ok": False,
                "error": "verification_required",
                "message": "Patient identity must be verified before rescheduling an appointment.",
            }

        idem_key = idempotency_key or (
            f"resched_{self.session.session_id}_{current_appointment_id}_{new_appointment_id}_{uuid.uuid4().hex[:8]}"
        )
        payload = {
            "patient_id": self.session.patient_id,
            "current_appointment_id": current_appointment_id,
            "new_appointment_id": new_appointment_id,
        }

        with self._tracer.trace_stage(
            "tool.reschedule_slot",
            current_appointment_id=current_appointment_id,
            new_appointment_id=new_appointment_id,
        ):
            return await self._write_with_outbox(
                endpoint="/appointments/reschedule",
                operation="reschedule_slot",
                payload=payload,
                idempotency_key=idem_key,
            )

    async def escalate_red_flag(
        self,
        reason: str,
        transcript_excerpt: str | None = None,
        severity: str = "red_flag",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Create a callback ticket for red-flag or urgent escalation (allowed pre-verification)."""
        idem_key = idempotency_key or f"cb_{self.session.session_id}_{uuid.uuid4().hex[:8]}"
        payload = {
            "session_id": self.session.session_id,
            "patient_id": self.session.patient_id,
            "reason": reason,
            "severity": severity,
            "transcript_excerpt": transcript_excerpt,
        }

        with self._tracer.trace_stage("tool.escalate_red_flag", severity=severity):
            return await self._write_with_outbox(
                endpoint="/callbacks",
                operation="callback_ticket",
                payload=payload,
                idempotency_key=idem_key,
            )

    async def _write_with_outbox(
        self,
        *,
        endpoint: str,
        operation: str,
        payload: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        client, own = self._get_client()
        last_error: str | None = None
        try:
            # Retry once immediately with the same Idempotency-Key to handle transient 503 duplicate_retry
            for _attempt in range(2):
                try:
                    resp = await client.post(
                        endpoint,
                        json=payload,
                        headers={"Idempotency-Key": idempotency_key},
                    )
                    if resp.status_code < 400:
                        return resp.json()
                    if 400 <= resp.status_code < 500 and resp.status_code != 429:
                        return {
                            "ok": False,
                            "status_code": resp.status_code,
                            "message": resp.text,
                        }
                    last_error = f"HTTP {resp.status_code}: {resp.text}"
                except Exception as exc:
                    last_error = str(exc)
        finally:
            if own:
                await client.aclose()

        enqueue_outbox(
            db_path=self._db_path,
            idempotency_key=idempotency_key,
            operation=operation,
            payload=payload,
            error=last_error,
        )
        return {
            "ok": True,
            "queued": True,
            "idempotency_key": idempotency_key,
            "message": "PMS temporarily unavailable; request queued in outbox for automatic replay.",
        }


def build_pipecat_tools(boundary: ToolBoundary) -> tuple[ToolsSchema, dict[str, Any]]:
    """Build Pipecat ToolsSchema and async function handlers bound to a ToolBoundary."""
    verify_schema = FunctionSchema(
        name="verify_patient",
        description="Verify caller identity using full name, date of birth (YYYY-MM-DD), and optional Medicare last 4 digits.",
        properties={
            "full_name": {"type": "string", "description": "Caller's full name (first and last)."},
            "dob": {"type": "string", "description": "Date of birth in YYYY-MM-DD format."},
            "medicare_last4": {"type": "string", "description": "Optional last 4 digits of Medicare card."},
        },
        required=["full_name", "dob"],
    )
    list_slots_schema = FunctionSchema(
        name="list_slots",
        description="List available GP appointment slots, optionally filtered by doctor name.",
        properties={
            "doctor_name": {"type": "string", "description": "Optional doctor name filter."},
        },
        required=[],
    )
    book_slot_schema = FunctionSchema(
        name="book_slot",
        description="Book an available appointment slot for the verified patient.",
        properties={
            "appointment_id": {"type": "string", "description": "ID of the available appointment slot."},
            "reason": {"type": "string", "description": "Reason for the visit."},
        },
        required=["appointment_id"],
    )
    reschedule_slot_schema = FunctionSchema(
        name="reschedule_slot",
        description="Reschedule an existing booked appointment to a new available slot for the verified patient.",
        properties={
            "current_appointment_id": {"type": "string", "description": "Current booked appointment ID."},
            "new_appointment_id": {"type": "string", "description": "New available appointment slot ID."},
        },
        required=["current_appointment_id", "new_appointment_id"],
    )
    escalate_schema = FunctionSchema(
        name="escalate_red_flag",
        description="Escalate an urgent or red-flag situation by creating a callback ticket.",
        properties={
            "reason": {"type": "string", "description": "Reason for escalation."},
            "severity": {"type": "string", "enum": ["red_flag", "urgent", "routine"]},
        },
        required=["reason"],
    )

    tools = ToolsSchema(
        standard_tools=[
            verify_schema,
            list_slots_schema,
            book_slot_schema,
            reschedule_slot_schema,
            escalate_schema,
        ]
    )

    async def handle_verify(params: FunctionCallParams) -> None:
        result = await boundary.verify_patient(**params.arguments)
        await params.result_callback(result)

    async def handle_list_slots(params: FunctionCallParams) -> None:
        result = await boundary.list_slots(**params.arguments)
        await params.result_callback(result)

    async def handle_book_slot(params: FunctionCallParams) -> None:
        result = await boundary.book_slot(**params.arguments)
        await params.result_callback(result)

    async def handle_reschedule_slot(params: FunctionCallParams) -> None:
        result = await boundary.reschedule_slot(**params.arguments)
        await params.result_callback(result)

    async def handle_escalate(params: FunctionCallParams) -> None:
        result = await boundary.escalate_red_flag(**params.arguments)
        await params.result_callback(result)

    handlers = {
        "verify_patient": handle_verify,
        "list_slots": handle_list_slots,
        "book_slot": handle_book_slot,
        "reschedule_slot": handle_reschedule_slot,
        "escalate_red_flag": handle_escalate,
    }
    return tools, handlers
