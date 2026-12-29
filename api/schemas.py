"""HTTP response schemas."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]


class LyricSyncResponse(BaseModel):
    """Line boundaries in seconds from the start of the uploaded WAV."""

    text: str
    start: float
    end: float


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
