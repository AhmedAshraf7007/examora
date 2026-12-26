"""api/schemas.py - request / response bodies of the HTTP endpoints (see docs/API.md)."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

ID_PATTERN = r"^[A-Za-z0-9._-]{1,64}$"


class SessionIds(BaseModel):
    student_id: str = Field(..., pattern=ID_PATTERN, description="student id from the main backend")
    exam_id: str = Field(..., pattern=ID_PATTERN, description="exam id from the main backend")
    session_id: str = Field(..., pattern=ID_PATTERN,
                            description="unique id of this verification / monitoring session")


class PreExamRequest(SessionIds):
    reference_image: Optional[str] = Field(
        None, description="the student's registered photo: base64 JPEG/PNG (a data: URL "
                          "prefix is accepted). Required unless EXAMORA_DEV_REFERENCE is set.")


class MonitoringOptions(BaseModel):
    phone_detection: bool = True
    eye_tracking: bool = True
    evidence: bool = True
    test_mode_interval: Optional[float] = Field(
        None, ge=10, description="TESTING ONLY (EXAMORA_ALLOW_TEST_MODE=1): random identity "
                                 "validation interval in seconds instead of 300")


class MonitoringRequest(PreExamRequest):
    pre_exam_session_id: Optional[str] = Field(
        None, pattern=ID_PATTERN,
        description="the passed pre-exam session of the same student and exam "
                    "(required while EXAMORA_REQUIRE_PRE_EXAM=1)")
    options: MonitoringOptions = MonitoringOptions()


class SessionCreated(BaseModel):
    session_id: str
    student_id: str
    exam_id: str
    program: str
    websocket_path: str
    client_token: str = Field(..., description="give ONLY to this student's browser; it "
                                               "sends it as the first WebSocket message")
    token_expires_in: float
    recommended_fps: float
    frame_width: int
    frame_height: int


class StopRequest(BaseModel):
    session_id: str = Field(..., pattern=ID_PATTERN)
    reason: str = Field("exam finished", max_length=200)


class SessionStatus(BaseModel):
    session_id: str
    student_id: str
    exam_id: str
    program: str
    state: str
    connected: bool
    frames_processed: int
    frames_dropped: int
    warnings_total: int
    final: Optional[Dict[str, Any]] = None
    last: Optional[Dict[str, Any]] = None


class ViolationList(BaseModel):
    session_id: str
    student_id: str
    exam_id: str
    violations: List[Dict[str, Any]]
