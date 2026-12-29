"""HTTP routes for the alignment service."""

from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile

from .exceptions import FileTooLarge
from .schemas import ErrorResponse, HealthResponse, LyricSyncResponse

router = APIRouter()
MAX_AUDIO_BYTES = 512 * 1024 * 1024


@router.get("/health", tags=["health"])
async def health() -> HealthResponse:
    """Check HTTP liveness without loading the model or probing the GPU."""
    return HealthResponse(status="ok")


@router.post(
    "/api/v1/alignments",
    tags=["alignment"],
    response_model=list[LyricSyncResponse],
    responses={status: {"model": ErrorResponse} for status in (400, 413, 422, 500, 503)},
)
def align(
    request: Request,
    audio: Annotated[UploadFile, File(description="Vocal WAV, full song or excerpt")],
    lyrics: Annotated[str, Form(description="Plain text, one lyric line per line")],
):
    """Align lyrics relative to the uploaded WAV. No original track offset is applied."""
    if audio.size is not None and audio.size > MAX_AUDIO_BYTES:
        raise FileTooLarge()
    return request.state.aligner.generate(audio.file, lyrics)
