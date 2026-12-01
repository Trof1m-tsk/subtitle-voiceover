"""Subtitle voice-over backend.

POST /api/frame  (multipart: image=<jpeg subtitle strip>, last_text, voice, rate)
  1. Reads the subtitle text from the image with a Claude vision model.
  2. Skips it if it's the same line as last_text (fuzzy match).
  3. Synthesizes Russian speech with edge-tts and returns it as base64 mp3.

The frontend (PWA) is served from ../frontend on the same origin.
"""

from __future__ import annotations

import base64
import difflib
import hmac
import json
import logging
import os
import re
import time
from pathlib import Path

from xml.sax.saxutils import escape as xml_escape

import edge_tts
import httpx
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

load_dotenv(Path(__file__).parent / ".env")

MODEL = os.getenv("OCR_MODEL", "claude-haiku-4-5")
DEFAULT_VOICE = os.getenv("TTS_VOICE", "ru-RU-DmitryNeural")
SAME_LINE_RATIO = float(os.getenv("SAME_LINE_RATIO", "0.85"))
# If set, every /api/* call (except health) must send header X-Access-Token with this value.
ACCESS_TOKEN = os.getenv("ACCESS_TOKEN", "")
# Official Azure Speech (same neural voices as edge-tts). Needed on servers: Microsoft blocks
# the free edge-tts endpoint for datacenter IPs.
AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY", "")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "westeurope")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("voiceover")

client = AsyncAnthropic()  # reads ANTHROPIC_API_KEY
http = httpx.AsyncClient(timeout=20)
app = FastAPI(title="Subtitle voice-over")


@app.middleware("http")
async def require_access_token(request: Request, call_next):
    path = request.url.path
    if ACCESS_TOKEN and path.startswith("/api/") and path != "/api/health":
        given = request.headers.get("x-access-token", "")
        if not hmac.compare_digest(given.encode(), ACCESS_TOKEN.encode()):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
    return await call_next(request)

OCR_PROMPT = """На изображении полоса с экрана телевизора, снятая камерой телефона.
В ней могут быть субтитры видеоигры на русском языке (обычно белый текст).

Задача: дословно прочитать текст субтитров.
- Исправь только явные ошибки распознавания (искажённые буквы), не перефразируй.
- Если перед репликой есть имя говорящего (например «Артур:»), вынеси его в поле speaker.
- Если субтитров нет или текст нечитаем, верни пустую строку в text.

Ответь ТОЛЬКО JSON без пояснений:
{"speaker": "<имя или пустая строка>", "text": "<реплика>"}"""


def normalize(s: str) -> str:
    s = s.lower().replace("ё", "е")
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def is_same_line(a: str, b: str) -> bool:
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return False
    if a == b:
        return True
    shorter, longer = sorted((a, b), key=len)
    if shorter in longer and len(shorter) >= 0.7 * len(longer):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= SAME_LINE_RATIO


def parse_ocr_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return {"speaker": "", "text": ""}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"speaker": "", "text": ""}
    return {
        "speaker": str(data.get("speaker") or "").strip(),
        "text": str(data.get("text") or "").strip(),
    }


async def ocr(image_bytes: bytes, media_type: str) -> dict:
    resp = await client.messages.create(
        model=MODEL,
        max_tokens=400,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64.b64encode(image_bytes).decode(),
                        },
                    },
                    {"type": "text", "text": OCR_PROMPT},
                ],
            }
        ],
    )
    raw = "".join(block.text for block in resp.content if block.type == "text")
    log.info("OCR raw: %s", raw.replace("\n", " ")[:300])
    return parse_ocr_json(raw)


async def synthesize(text: str, voice: str, rate: str) -> bytes:
    """Azure Speech if configured (works from servers), otherwise free edge-tts (works from home IPs only)."""
    if AZURE_SPEECH_KEY:
        return await synthesize_azure(text, voice, rate)
    return await synthesize_edge(text, voice, rate)


async def synthesize_azure(text: str, voice: str, rate: str) -> bytes:
    lang = "-".join(voice.split("-")[:2])  # ru-RU-DmitryNeural -> ru-RU
    ssml = (
        f"<speak version='1.0' xml:lang='{lang}'>"
        f"<voice name='{xml_escape(voice)}'><prosody rate='{xml_escape(rate)}'>{xml_escape(text)}</prosody></voice>"
        "</speak>"
    )
    resp = await http.post(
        f"https://{AZURE_SPEECH_REGION}.tts.speech.microsoft.com/cognitiveservices/v1",
        content=ssml.encode(),
        headers={
            "Ocp-Apim-Subscription-Key": AZURE_SPEECH_KEY,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3",
            "User-Agent": "subtitle-voiceover",
        },
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Azure TTS {resp.status_code}: {resp.text[:200]}")
    return resp.content


async def synthesize_edge(text: str, voice: str, rate: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return bytes(audio)


@app.get("/api/health")
async def health():
    return {"ok": True, "model": MODEL, "tts": "azure" if AZURE_SPEECH_KEY else "edge"}


@app.post("/api/tts")
async def tts(text: str = Form(...), voice: str = Form(DEFAULT_VOICE), rate: str = Form("+10%")):
    """Plain text -> speech. Used by the 'test sound' button."""
    audio = await synthesize(text, voice, rate)
    return {"status": "new", "text": text, "audio": base64.b64encode(audio).decode()}


@app.post("/api/frame")
async def frame(
    image: UploadFile = File(...),
    last_text: str = Form(""),
    voice: str = Form(DEFAULT_VOICE),
    rate: str = Form("+10%"),
):
    t0 = time.perf_counter()
    image_bytes = await image.read()
    media_type = image.content_type if image.content_type in ("image/jpeg", "image/png", "image/webp") else "image/jpeg"

    try:
        result = await ocr(image_bytes, media_type)
    except Exception as exc:  # noqa: BLE001
        log.exception("OCR failed")
        return JSONResponse({"error": f"ocr: {exc}"}, status_code=502)
    t_ocr = time.perf_counter() - t0

    text = result["text"]
    if not text:
        return {"status": "empty", "ocr_ms": round(t_ocr * 1000)}
    if is_same_line(text, last_text):
        return {"status": "same", "text": text, "ocr_ms": round(t_ocr * 1000)}

    if voice == "device":  # the phone speaks it with its built-in voice
        log.info("[%s] %s  (ocr %.0f ms, device voice)", result["speaker"] or "-", text, t_ocr * 1000)
        return {"status": "new", "speaker": result["speaker"], "text": text,
                "ocr_ms": round(t_ocr * 1000), "total_ms": round(t_ocr * 1000)}

    try:
        audio = await synthesize(text, voice, rate)
    except Exception as exc:  # noqa: BLE001
        log.exception("TTS failed")
        return JSONResponse({"error": f"tts: {exc}", "text": text}, status_code=502)
    t_total = time.perf_counter() - t0

    log.info("[%s] %s  (ocr %.0f ms, total %.0f ms)", result["speaker"] or "-", text, t_ocr * 1000, t_total * 1000)
    return {
        "status": "new",
        "speaker": result["speaker"],
        "text": text,
        "audio": base64.b64encode(audio).decode(),
        "ocr_ms": round(t_ocr * 1000),
        "total_ms": round(t_total * 1000),
    }


# Frontend (must be mounted after the API routes).
app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "frontend", html=True), name="frontend")
