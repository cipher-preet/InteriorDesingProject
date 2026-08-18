from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.analysis import router as analysis_router
from app.api.health import router as health_router
from app.api.semantic import router as semantic_router
from app.config import get_settings

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.upload_directory.mkdir(parents=True, exist_ok=True)
    settings.processed_directory.mkdir(parents=True, exist_ok=True)

    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Analyze kitchen layouts using OpenCV.",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(analysis_router)
app.include_router(semantic_router)
app.mount("/files", StaticFiles(directory=settings.processed_directory, check_dir=False), name="files")


@app.get("/")
async def root() -> dict:
    return {
        "message": settings.app_name,
        "docs": "/docs",
    }
