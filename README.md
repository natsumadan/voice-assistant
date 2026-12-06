# Voice Assistant

Real-time voice agent built with [Pipecat](https://www.pipecat.ai/), `SmallWebRTCTransport`, and Google's **Gemini Live API**.

## Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)
- A Google Gemini API key (`GOOGLE_API_KEY`)

## Setup

1. Create your `.env` file from the template and add your API key:

   ```bash
   cp .env.example .env
   ```

2. Dependencies are managed with `uv` (already installed in `.venv`). If you need to sync on another machine:

   ```bash
   uv sync
   ```

## Run

Start the development server with the WebRTC transport:

```bash
uv run bot.py -t webrtc
```

Then open **`http://localhost:7860/client/`** (or the URL printed in the terminal) in your browser, click **Connect**, and start speaking.

## Project Structure

- `bot.py` — Pipecat pipeline (`SmallWebRTCTransport` + `GeminiLiveLLMService` + `LLMContextAggregatorPair`)
- `.env.example` — Environment variable template (`GOOGLE_API_KEY`, `GEMINI_VOICE`, `GEMINI_MODEL`)
- `pyproject.toml` — Project configuration and dependencies
# voice-assistant
<img width="1917" height="953" alt="Screenshot from 2026-12-07 10-44-45" src="https://github.com/user-attachments/assets/de6182be-ce36-462e-bb3a-5aff7f92b8b6" />
