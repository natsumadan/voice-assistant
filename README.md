# Care GP Voice Assistant

Real-time GP clinic voice agent built with **Pipecat (`PipelineWorker`)**, **Deepgram STT**, **Deterministic Red-Flag Guard**, **Gemini 2.5 Flash**, **Cartesia TTS**, **FastAPI + SQLite Mock Best Practice PMS**, **Outbox Retry Worker**, and **LangSmith (APAC)** telemetry.

## Setup

1. Copy `.env.example` to `.env` and fill in `DEEPGRAM_API_KEY`, `GOOGLE_API_KEY`, and `CARTESIA_API_KEY`:

   ```bash
   cp .env.example .env
   ```

2. Install/sync dependencies (already installed in `.venv`):

   ```bash
   uv sync
   ```

## Run

1. **Start the Mock Best Practice PMS + Outbox Retry Worker** (Terminal 1):

   ```bash
   uv run python -m voice_assistant.pms
   ```

2. **Start the Pipecat WebRTC Voice Agent** (Terminal 2):

   ```bash
   uv run bot.py -t webrtc
   ```

3. Open **`http://localhost:7860/client/`** in a standard system browser (Chrome, Firefox, or Edge), allow microphone access, and click **Connect**.

## Fault Injection Testing

Toggle PMS faults at runtime via `/admin/fault` (`none`, `stall_2s`, `http_500`, `duplicate_retry`):

```bash
curl -X POST http://127.0.0.1:8000/admin/fault -H "Content-Type: application/json" -d '{"mode": "http_500"}'
curl http://127.0.0.1:8000/admin/outbox
curl -X POST http://127.0.0.1:8000/admin/fault -H "Content-Type: application/json" -d '{"mode": "none"}'
```

## Tests

```bash
uv run pytest
```
