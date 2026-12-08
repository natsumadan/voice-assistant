"""Per-call session state enforcing verification before PMS writes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SessionState:
    """Tracks caller verification status for the active voice session."""

    session_id: str
    verified: bool = False
    patient_id: str | None = None
    patient_name: str | None = None
    dob: str | None = None
