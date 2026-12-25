from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.adapters.ollama import OllamaAdapter
from app.benchmarks import BenchmarkRunner
from app.config import Settings, load_settings
from app.db import DatabaseManager
from app.events import LiveEventHub
from app.hardware import HardwarePoller, HardwareReader, SystemHardwareReader
from app.routes import benchmarks, calls, metrics, proxy, stream

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def create_app(
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
    hardware_reader: HardwareReader | None = None,
) -> FastAPI:
    resolved_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            timeout=resolved_settings.upstream_timeout_s,
            follow_redirects=False,
        )
        events = LiveEventHub()
        adapter = OllamaAdapter(
            base_url=resolved_settings.ollama_base_url,
            http_client=client,
            metadata_timeout_s=resolved_settings.metadata_timeout_s,
        )
        db = DatabaseManager(
            db_path=resolved_settings.db_path,
            enricher=adapter.enrich_record,
            on_persisted=events.publish_call_completed,
        )
        reader = hardware_reader or SystemHardwareReader(
            gpu_index=resolved_settings.hardware_gpu_index,
        )
        poller = HardwarePoller(
            reader=reader,
            db=db,
            events=events,
            active_interval_ms=resolved_settings.hardware_poll_interval_ms,
            idle_interval_ms=resolved_settings.hardware_idle_poll_interval_ms,
            enabled=resolved_settings.hardware_polling_enabled,
        )
        events.set_on_call_started(poller.notify_call_started)
        benchmark_runner = BenchmarkRunner(
            settings=resolved_settings,
            http_client=client,
            adapter=adapter,
            db=db,
            events=events,
        )

        await db.start()
        await poller.start()

        app.state.settings = resolved_settings
        app.state.http_client = client
        app.state.events = events
        app.state.adapter = adapter
        app.state.db = db
        app.state.poller = poller
        app.state.benchmark_runner = benchmark_runner

        try:
            yield
        finally:
            await benchmark_runner.stop()
            events.set_on_call_started(None)
            await poller.stop()
            await db.stop()
            if owns_client:
                await client.aclose()

    app = FastAPI(
        title="Local AI Agent Monitor Proxy",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8787",
            "http://localhost:8787",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(calls.router)
    app.include_router(metrics.router)
    app.include_router(benchmarks.router)
    app.include_router(stream.router)
    app.include_router(proxy.router)

    index_file = FRONTEND_DIST / "index.html"
    assets_dir = FRONTEND_DIST / "assets"
    if index_file.is_file():
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        async def serve_dashboard():
            return FileResponse(str(index_file))

    return app


app = create_app()


if __name__ == "__main__":
    cfg = load_settings()
    uvicorn.run(app, host=cfg.host, port=cfg.port)
