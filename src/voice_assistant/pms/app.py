"""FastAPI Mock Best Practice PMS server with SQLite, idempotency, and fault injection."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse

from voice_assistant.pms.db import DEFAULT_DB_PATH, db_session, init_db
from voice_assistant.pms.models import (
    AppointmentActionResponse,
    BookSlotRequest,
    CallbackTicketRequest,
    CallbackTicketResponse,
    FaultConfig,
    FaultMode,
    RescheduleSlotRequest,
    SlotInfo,
    VerifyPatientRequest,
    VerifyPatientResponse,
)


def _hash_payload(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def create_pms_app(db_path: str | Path = DEFAULT_DB_PATH) -> FastAPI:
    """Create the Mock Best Practice PMS FastAPI application."""
    init_db(db_path)
    app = FastAPI(title="Mock Best Practice PMS", version="0.1.0")
    app.state.db_path = Path(db_path)
    app.state.fault_mode = FaultMode.NONE
    app.state.duplicate_retry_seen: set[str] = set()

    async def _maybe_inject_pre_fault() -> None:
        mode: FaultMode = app.state.fault_mode
        if mode == FaultMode.STALL_2S:
            await asyncio.sleep(2.0)
        elif mode == FaultMode.HTTP_500:
            raise HTTPException(status_code=500, detail="Simulated PMS outage (http_500)")

    def _maybe_inject_post_write_fault(idem_key: str) -> None:
        if app.state.fault_mode == FaultMode.DUPLICATE_RETRY:
            if idem_key not in app.state.duplicate_retry_seen:
                app.state.duplicate_retry_seen.add(idem_key)
                raise HTTPException(
                    status_code=503,
                    detail="Simulated transient failure after write (duplicate_retry)",
                )

    def _check_idempotency(
        conn, key: str, endpoint: str, payload: dict[str, Any]
    ) -> JSONResponse | None:
        req_hash = _hash_payload(payload)
        row = conn.execute(
            "SELECT request_hash, response_json, status_code FROM idempotency_keys WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        if row["request_hash"] != req_hash:
            raise HTTPException(
                status_code=409,
                detail="Idempotency-Key reused with a different request payload",
            )
        return JSONResponse(
            content=json.loads(row["response_json"]),
            status_code=row["status_code"],
        )

    def _save_idempotency(
        conn, key: str, endpoint: str, payload: dict[str, Any], response_data: dict[str, Any], status_code: int = 200
    ) -> None:
        conn.execute(
            """
            INSERT INTO idempotency_keys (key, endpoint, request_hash, response_json, status_code)
            VALUES (?, ?, ?, ?, ?)
            """,
            (key, endpoint, _hash_payload(payload), json.dumps(response_data), status_code),
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "fault_mode": app.state.fault_mode.value}

    @app.get("/admin/fault", response_model=FaultConfig)
    async def get_fault() -> FaultConfig:
        return FaultConfig(mode=app.state.fault_mode)

    @app.post("/admin/fault", response_model=FaultConfig)
    async def set_fault(config: FaultConfig) -> FaultConfig:
        app.state.fault_mode = config.mode
        if config.mode != FaultMode.DUPLICATE_RETRY:
            app.state.duplicate_retry_seen.clear()
        return FaultConfig(mode=app.state.fault_mode)

    @app.get("/admin/outbox")
    async def list_outbox() -> list[dict[str, Any]]:
        with db_session(app.state.db_path) as conn:
            rows = conn.execute(
                "SELECT id, idempotency_key, operation, payload_json, status, attempts, last_error, created_at, updated_at FROM outbox ORDER BY id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    @app.post("/patients/verify", response_model=VerifyPatientResponse)
    async def verify_patient(req: VerifyPatientRequest) -> VerifyPatientResponse:
        await _maybe_inject_pre_fault()
        parts = req.full_name.strip().split()
        if len(parts) < 2:
            return VerifyPatientResponse(
                verified=False,
                message="Please provide both first and last name.",
            )
        first_name, last_name = parts[0], parts[-1]

        with db_session(app.state.db_path) as conn:
            row = conn.execute(
                """
                SELECT id, first_name, last_name, medicare_last4
                FROM patients
                WHERE LOWER(first_name) = LOWER(?)
                  AND LOWER(last_name) = LOWER(?)
                  AND dob = ?
                """,
                (first_name, last_name, req.dob.strip()),
            ).fetchone()

            if row is None:
                return VerifyPatientResponse(
                    verified=False,
                    message="No matching patient record found for that name and date of birth.",
                )

            if req.medicare_last4 and row["medicare_last4"] != req.medicare_last4.strip():
                return VerifyPatientResponse(
                    verified=False,
                    message="Medicare last 4 digits did not match our records.",
                )

            return VerifyPatientResponse(
                verified=True,
                patient_id=row["id"],
                patient_name=f"{row['first_name']} {row['last_name']}",
                message="Patient verified.",
            )

    @app.get("/slots", response_model=list[SlotInfo])
    async def list_slots(
        doctor_name: str | None = Query(default=None),
    ) -> list[SlotInfo]:
        await _maybe_inject_pre_fault()
        query = """
            SELECT a.id AS appointment_id, d.id AS doctor_id, d.name AS doctor_name,
                   a.slot_time, a.status
            FROM appointments a
            JOIN doctors d ON d.id = a.doctor_id
            WHERE a.status = 'available'
        """
        params: tuple[Any, ...] = ()
        if doctor_name:
            query += " AND LOWER(d.name) LIKE LOWER(?)"
            params = (f"%{doctor_name.strip()}%",)
        query += " ORDER BY a.slot_time ASC"

        with db_session(app.state.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            return [SlotInfo(**dict(r)) for r in rows]

    @app.post("/appointments/book", response_model=AppointmentActionResponse)
    async def book_slot(
        req: BookSlotRequest,
        x_idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        await _maybe_inject_pre_fault()
        idem_key = x_idempotency_key or req.idempotency_key or str(uuid.uuid4())
        payload = req.model_dump(exclude={"idempotency_key"})

        with db_session(app.state.db_path) as conn:
            cached = _check_idempotency(conn, idem_key, "/appointments/book", payload)
            if cached is not None:
                return cached

            slot = conn.execute(
                """
                SELECT a.id, a.status, a.slot_time, d.name AS doctor_name
                FROM appointments a
                JOIN doctors d ON d.id = a.doctor_id
                WHERE a.id = ?
                """,
                (req.appointment_id,),
            ).fetchone()
            if slot is None:
                raise HTTPException(status_code=404, detail="Appointment slot not found")
            if slot["status"] != "available":
                raise HTTPException(status_code=409, detail="Appointment slot is no longer available")

            conn.execute(
                """
                UPDATE appointments
                SET patient_id = ?, status = 'booked', reason = ?, updated_at = datetime('now')
                WHERE id = ? AND status = 'available'
                """,
                (req.patient_id, req.reason, req.appointment_id),
            )

            resp = AppointmentActionResponse(
                ok=True,
                appointment_id=req.appointment_id,
                status="booked",
                doctor_name=slot["doctor_name"],
                slot_time=slot["slot_time"],
                message=f"Booked {slot['doctor_name']} at {slot['slot_time']}.",
            )
            _save_idempotency(conn, idem_key, "/appointments/book", payload, resp.model_dump())

        _maybe_inject_post_write_fault(idem_key)
        return resp

    @app.post("/appointments/reschedule", response_model=AppointmentActionResponse)
    async def reschedule_slot(
        req: RescheduleSlotRequest,
        x_idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        await _maybe_inject_pre_fault()
        idem_key = x_idempotency_key or req.idempotency_key or str(uuid.uuid4())
        payload = req.model_dump(exclude={"idempotency_key"})

        with db_session(app.state.db_path) as conn:
            cached = _check_idempotency(conn, idem_key, "/appointments/reschedule", payload)
            if cached is not None:
                return cached

            current = conn.execute(
                "SELECT id, patient_id, status, reason FROM appointments WHERE id = ?",
                (req.current_appointment_id,),
            ).fetchone()
            if current is None or current["patient_id"] != req.patient_id or current["status"] != "booked":
                raise HTTPException(
                    status_code=404,
                    detail="Current booked appointment not found for this patient",
                )

            target = conn.execute(
                """
                SELECT a.id, a.status, a.slot_time, d.name AS doctor_name
                FROM appointments a
                JOIN doctors d ON d.id = a.doctor_id
                WHERE a.id = ?
                """,
                (req.new_appointment_id,),
            ).fetchone()
            if target is None or target["status"] != "available":
                raise HTTPException(status_code=409, detail="Target appointment slot is not available")

            conn.execute(
                """
                UPDATE appointments
                SET patient_id = NULL, status = 'available', reason = NULL, updated_at = datetime('now')
                WHERE id = ?
                """,
                (req.current_appointment_id,),
            )
            conn.execute(
                """
                UPDATE appointments
                SET patient_id = ?, status = 'booked', reason = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (req.patient_id, current["reason"] or "Rescheduled consultation", req.new_appointment_id),
            )

            resp = AppointmentActionResponse(
                ok=True,
                appointment_id=req.new_appointment_id,
                status="booked",
                doctor_name=target["doctor_name"],
                slot_time=target["slot_time"],
                message=f"Rescheduled to {target['doctor_name']} at {target['slot_time']}.",
            )
            _save_idempotency(conn, idem_key, "/appointments/reschedule", payload, resp.model_dump())

        _maybe_inject_post_write_fault(idem_key)
        return resp

    @app.post("/callbacks", response_model=CallbackTicketResponse)
    async def create_callback_ticket(
        req: CallbackTicketRequest,
        x_idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        await _maybe_inject_pre_fault()
        idem_key = x_idempotency_key or req.idempotency_key or str(uuid.uuid4())
        payload = req.model_dump(exclude={"idempotency_key"})

        with db_session(app.state.db_path) as conn:
            cached = _check_idempotency(conn, idem_key, "/callbacks", payload)
            if cached is not None:
                return cached

            ticket_id = f"cb_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO callback_tickets (id, session_id, patient_id, reason, severity, transcript_excerpt)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    req.session_id,
                    req.patient_id,
                    req.reason,
                    req.severity,
                    req.transcript_excerpt,
                ),
            )
            resp = CallbackTicketResponse(
                ticket_id=ticket_id,
                session_id=req.session_id,
                severity=req.severity,
                status="open",
            )
            _save_idempotency(conn, idem_key, "/callbacks", payload, resp.model_dump())

        _maybe_inject_post_write_fault(idem_key)
        return resp

    return app


app = create_pms_app()
