"""Translate engine and request failures into the public HTTP error contract."""

import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from lrc_generator.errors import (
    AlignmentInputError, InvalidAudio, InvalidAudioFormat, InvalidLyrics,
    ModelLoadError, UnsupportedCharacter,
)

from .schemas import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)


class ServerBusy(Exception):
    pass


class FileTooLarge(Exception):
    pass


def error(status: int, code: str, message: str, headers=None) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status, content=body.model_dump(), headers=headers)


def register_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        fields = {item["loc"][-1] for item in exc.errors() if item["loc"]}
        if "audio" in fields:
            return error(422, "INVALID_AUDIO_FORMAT", "Provide a WAV file in the audio field")
        if "lyrics" in fields:
            return error(422, "INVALID_LYRICS", "Provide plain text in the lyrics field")
        return error(422, "INVALID_REQUEST", "Invalid request fields")

    @app.exception_handler(AlignmentInputError)
    async def invalid_input(request: Request, exc: AlignmentInputError):
        codes = {
            InvalidAudioFormat: "INVALID_AUDIO_FORMAT",
            InvalidAudio: "INVALID_AUDIO",
            InvalidLyrics: "INVALID_LYRICS",
            UnsupportedCharacter: "UNSUPPORTED_CHARACTER",
        }
        return error(422, codes.get(type(exc), "INVALID_INPUT"), str(exc))

    @app.exception_handler(FileTooLarge)
    async def too_large(request: Request, exc: FileTooLarge):
        return error(413, "FILE_TOO_LARGE", "Audio exceeds the upload limit")

    @app.exception_handler(ServerBusy)
    async def busy(request: Request, exc: ServerBusy):
        return error(503, "SERVER_BUSY", "Alignment service is busy")

    @app.exception_handler(ModelLoadError)
    async def unavailable(request: Request, exc: ModelLoadError):
        logger.exception("Alignment model initialization failed")
        return error(503, "MODEL_UNAVAILABLE", "Alignment model is unavailable")

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        status = HTTPStatus(exc.status_code)
        return error(status.value, status.name, status.phrase, headers=exc.headers)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        return error(500, "INTERNAL_ERROR", "Alignment service failed unexpectedly")
