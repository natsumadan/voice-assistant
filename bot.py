"""Care GP Voice Agent: Pipecat PipelineWorker (Deepgram STT -> Red-Flag Guard -> Gemini 2.5 Flash -> Cartesia TTS)."""

from __future__ import annotations

import os
import uuid

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from voice_assistant.pipeline.red_flag_guard import RedFlagGuardProcessor
from voice_assistant.pms.db import DEFAULT_DB_PATH, init_db
from voice_assistant.telemetry.langsmith_tracer import SessionTracer
from voice_assistant.tools.boundary import ToolBoundary, build_pipecat_tools
from voice_assistant.tools.session import SessionState

load_dotenv(override=True)

SYSTEM_INSTRUCTION = (
    "You are a helpful, calm GP clinic reception voice assistant in Australia. "
    "Keep responses concise and conversational. "
    "You MUST verify the caller's identity with `verify_patient` (full name and date of birth) "
    "before calling `book_slot` or `reschedule_slot`. "
    "Always use tools for slot lookups, bookings, rescheduling, and urgent escalations."
)

transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
}


def _require_env(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and add it.")
    return val


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    """Configure and run the Care GP Pipecat PipelineWorker."""
    deepgram_key = _require_env("DEEPGRAM_API_KEY")
    google_key = _require_env("GOOGLE_API_KEY")
    cartesia_key = _require_env("CARTESIA_API_KEY")

    pms_base_url = os.getenv("PMS_BASE_URL", "http://127.0.0.1:8000")
    db_path = os.getenv("PMS_DB_PATH", str(DEFAULT_DB_PATH))
    init_db(db_path)

    session_id = getattr(runner_args, "session_id", None) or uuid.uuid4().hex
    session = SessionState(session_id=session_id)
    tracer = SessionTracer(session_id=session_id)
    boundary = ToolBoundary(
        session=session,
        pms_base_url=pms_base_url,
        db_path=db_path,
        tracer=tracer,
    )
    tools, tool_handlers = build_pipecat_tools(boundary)

    stt = DeepgramSTTService(api_key=deepgram_key)
    red_flag_guard = RedFlagGuardProcessor(boundary=boundary, tracer=tracer)

    llm_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    llm = GoogleLLMService(
        api_key=google_key,
        settings=GoogleLLMService.Settings(
            model=llm_model,
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )
    for tool_name, handler in tool_handlers.items():
        llm.register_function(tool_name, handler)

    cartesia_voice = os.getenv(
        "CARTESIA_VOICE_ID",
        "6c6e47ac-862e-45ed-9c18-4b5882baa605",
    )
    tts = CartesiaTTSService(
        api_key=cartesia_key,
        settings=CartesiaTTSService.Settings(voice=cartesia_voice),
    )

    context = LLMContext(
        messages=[
            {
                "role": "user",
                "content": "Greet the caller warmly as the Care GP clinic receptionist and ask how you can help.",
            }
        ],
        tools=tools,
    )
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            red_flag_guard,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"[{session_id}] Client connected: {client}")
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"[{session_id}] Client disconnected: {client}")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments) -> None:
    """Entry point invoked by Pipecat's development runner."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
