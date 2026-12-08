"""CLI entry point to run the Mock Best Practice PMS + Outbox Retry Worker."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from voice_assistant.pms.app import create_pms_app
from voice_assistant.pms.db import DEFAULT_DB_PATH
from voice_assistant.pms.outbox_worker import OutboxRetryWorker


def main() -> None:
    host = os.getenv("PMS_HOST", "127.0.0.1")
    port = int(os.getenv("PMS_PORT", "8000"))
    db_path = os.getenv("PMS_DB_PATH", str(DEFAULT_DB_PATH))

    pms_app = create_pms_app(db_path=db_path)
    worker = OutboxRetryWorker(
        db_path=db_path,
        pms_base_url=f"http://{host}:{port}",
        poll_interval_secs=2.0,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        task = asyncio.create_task(worker.run())
        try:
            yield
        finally:
            worker.stop()
            await task

    pms_app.router.lifespan_context = lifespan
    uvicorn.run(pms_app, host=host, port=port)


if __name__ == "__main__":
    main()
