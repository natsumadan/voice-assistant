"""Pydantic schemas for the Mock Best Practice PMS."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class FaultMode(str, Enum):
    """Injected fault modes for resilience and outbox testing."""

    NONE = "none"
    STALL_2S = "stall_2s"
    HTTP_500 = "http_500"
    DUPLICATE_RETRY = "duplicate_retry"


class FaultConfig(BaseModel):
    """Configuration payload for toggling PMS fault injection."""

    mode: FaultMode = FaultMode.NONE


class VerifyPatientRequest(BaseModel):
    """Patient identity verification payload."""

    full_name: str
    dob: str = Field(..., description="ISO date YYYY-MM-DD")
    medicare_last4: str | None = None


class VerifyPatientResponse(BaseModel):
    """Result of patient identity verification."""

    verified: bool
    patient_id: str | None = None
    patient_name: str | None = None
    message: str


class SlotInfo(BaseModel):
    """Available appointment slot."""

    appointment_id: str
    doctor_id: str
    doctor_name: str
    slot_time: str
    status: str


class BookSlotRequest(BaseModel):
    """Request to book an available appointment slot."""

    patient_id: str
    appointment_id: str
    reason: str = "General consultation"
    idempotency_key: str | None = None


class RescheduleSlotRequest(BaseModel):
    """Request to reschedule an existing booked appointment."""

    patient_id: str
    current_appointment_id: str
    new_appointment_id: str
    idempotency_key: str | None = None


class AppointmentActionResponse(BaseModel):
    """Response for booking or rescheduling an appointment."""

    ok: bool
    appointment_id: str
    status: str
    doctor_name: str | None = None
    slot_time: str | None = None
    message: str


class CallbackTicketRequest(BaseModel):
    """Request to create a callback / escalation ticket."""

    session_id: str
    patient_id: str | None = None
    reason: str
    severity: str = "red_flag"
    transcript_excerpt: str | None = None
    idempotency_key: str | None = None


class CallbackTicketResponse(BaseModel):
    """Created callback ticket."""

    ticket_id: str
    session_id: str
    severity: str
    status: str
