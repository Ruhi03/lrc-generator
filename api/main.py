"""Run from the repository root with uvicorn api.main:app --workers 1."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from lrc_generator import LRCGenerator

from .alignment import AlignmentService
from .exceptions import register_handlers
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Requests share this instance. Weights load on the first valid alignment.
    yield {"aligner": AlignmentService(LRCGenerator())}


app = FastAPI(
    lifespan=lifespan,
    title="LRC Generator API",
    description="Stateless lyric alignment for vocal WAV audio.",
)
register_handlers(app)
app.include_router(router)
