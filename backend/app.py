"""Subtitle voice-over backend.

POST /api/frame  (multipart: image=<jpeg subtitle strip>, last_text, voice, rate)
  1. Reads the subtitle text from the image with a Claude vision model.
  2. Skips it if it's the same line as last_text (fuzzy match).
  3. Synthesizes Russian speech with edge-tts and returns it as base64 mp3.

The frontend (PWA) is served from ../frontend on the same origin.
"""

from __future__ import annotations

import asyncio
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

MODEL = os.getenv("OCR_MODEL", "claude-haiku-5-5")
DEFAULT_VOICE = os.getenv("TTS_VOICE", "ru-RU-DmitryNeural")
SAME_LINE_RATIO = float(os.getenv("SAME_LINE_RATIO", "0.85"))
# If set, every /api/* call (except health) must send header X-Access-Token with this value.
ACCESS_TOKEN = os.getenv("ACCESS_TOKEN", "")
# Official Azure Speech (same neural voices as edge-tts). Needed on servers: Microsoft blocks
# the free edge-tts endpoint for datacenter IPs.
AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY", "")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "westeurope")
# ElevenLabs (voices are addressed as "el:<voice_id>"). Flash is cheaper and faster; multilingual_v2 sounds richer.
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5")

AZURE_VOICES = [
    {"id": "ru-RU-DmitryNeural", "name": "Дмитрий (Azure)", "gender": "male"},
    {"id": "ru-RU-SvetlanaNeural", "name": "Светлана (Azure)", "gender": "female"},
]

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
В ней могут быть субтитры игры Red Dead Redemption 2 на русском языке (обычно белый текст).

Задача: дословно прочитать текст субтитров.
- Исправь только явные ошибки распознавания (искажённые буквы), не перефразируй.
- Говорящий (speaker) это ТОЛЬКО имя в самом начале строки субтитра перед двоеточием, например «Артур:»,
  «Датч ван дер Линде:», "Сэди:" (имя может быть в кавычках или заглавными буквами). Вынеси его в speaker,
  в text не включай. Имя внутри самой реплики это обращение, а не говорящий: в «Привет, Артур, как дела?»
  speaker пустой (или имя из подписи в начале строки), а не Артур. Не угадывай говорящего по смыслу реплики.
- В полосе может быть несколько реплик сразу (например, Артур и Сьюзан). Верни КАЖДУЮ реплику отдельным
  элементом списка lines, в порядке сверху вниз, каждую со своим speaker. Одна реплика, перенесённая
  на две строки, это один элемент.
- speaker_gender: пол говорящего, "male" или "female".
  Сначала сверься со списком персонажей RDR2 ниже (имена в русской локализации могут писаться по-разному,
  сопоставляй по смыслу: «Эбигейл» = «Абигейл», «мисс Гримшоу» = «Сьюзан Гримшоу» и т.п.).
  Женщины: Сэди Адлер, Эбигейл Робертс (Марстон), Карен Джонс, Мэри-Бет Гаскилл, Тилли Джексон,
  Сьюзан Гримшоу (мисс Гримшоу), Молли О'Ши, Мэри Линтон, Шарлотта Бальфур, Пенелопа Брейтуэйт,
  Кэтрин Брейтуэйт, сестра Кальдерон, Эдит Даунс.
  Мужчины: Датч ван дер Линде, Хозия Мэтьюс, Джон Марстон, Джек Марстон, Хавьер Эскуэла, Билл Уильямсон,
  Чарльз Смит, Ленни Саммерс, Мика Белл, Шон Макгуайр, Киран Даффи, Пирсон (Саймон Пирсон),
  Леопольд Штраус, Дядюшка, преподобный Свонсон, Джозайя Трелони, Корнуолл, Энджело Бронте, Колм О'Дрисколл,
  агент Милтон, агент Росс, шериф Грей, шериф Малкольм, Хамиш, Рейнс Фолл, Игл Флайс, Альберт Мейсон,
  Бо Грей.
  Если персонажа нет в списке: определи по имени или по слову-обозначению («Прохожая», «Женщина»,
  «Продавщица» = female; «Незнакомец», «Мужчина», «Бандит», «Шериф» = male). Если имени нет вовсе,
  определи по грамматике реплики («я сказала», «я устала» = female). Если понять нельзя, верни "unknown".
- Если субтитров нет или текст нечитаем, верни пустой список lines.

Ответь ТОЛЬКО JSON без пояснений:
{"lines": [{"speaker": "<имя или пустая строка>", "speaker_gender": "male|female|unknown", "text": "<реплика>"}]}"""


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


def clean_speaker(name: str) -> str:
    """'«Артур»:' -> 'Артур' (quotes, colons and stray punctuation around the label removed)."""
    return re.sub(r'^[\s«»"„“”\'‘’:,.\-]+|[\s«»"„“”\'‘’:,.\-]+$', "", name or "")


def _parse_line(data: dict) -> dict:
    gender = str(data.get("speaker_gender") or "").strip().lower()
    return {
        "speaker": clean_speaker(str(data.get("speaker") or "")),
        "gender": gender if gender in ("male", "female") else "unknown",
        "text": str(data.get("text") or "").strip(),
    }


def parse_ocr_json(raw: str) -> list[dict]:
    """Model answer -> list of subtitle lines (top to bottom), empty texts dropped."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    items = data.get("lines") if isinstance(data.get("lines"), list) else [data]  # old single-line format
    lines = [_parse_line(x) for x in items if isinstance(x, dict)]
    return [ln for ln in lines if ln["text"]]


async def ocr(image_bytes: bytes, media_type: str) -> list[dict]:
    resp = await client.messages.create(
        model=MODEL,
        max_tokens=600,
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
    """ElevenLabs for "el:" voices; Azure Speech if configured; otherwise free edge-tts (home IPs only)."""
    if voice.startswith("el:"):
        return await synthesize_elevenlabs(text, voice[3:], rate)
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


def rate_to_speed(rate: str) -> float:
    """'+10%' -> 1.1, clamped to ElevenLabs' allowed 0.7..1.2."""
    try:
        pct = float(rate.strip().rstrip("%"))
    except ValueError:
        pct = 0.0
    return max(0.7, min(1.2, 1 + pct / 100))


async def synthesize_elevenlabs(text: str, voice_id: str, rate: str) -> bytes:
    if not ELEVENLABS_API_KEY:
        raise RuntimeError("ELEVENLABS_API_KEY is not set")
    resp = await http.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        params={"output_format": "mp3_44100_64"},
        headers={"xi-api-key": ELEVENLABS_API_KEY},
        json={
            "text": text,
            "model_id": ELEVENLABS_MODEL,
            # Only Flash/Turbo v2.5 accept an explicit language; other models detect it themselves.
            **({"language_code": "ru"} if "v2_5" in ELEVENLABS_MODEL else {}),
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75, "speed": rate_to_speed(rate)},
        },
    )
    if resp.status_code != 200:
        raise RuntimeError(f"ElevenLabs {resp.status_code}: {resp.text[:300]}")
    return resp.content


_el_voices_cache: tuple[float, list] | None = None


async def elevenlabs_voices() -> list:
    """Voices from the user's ElevenLabs account ("My Voices" + premade), cached for 10 minutes."""
    global _el_voices_cache
    if not ELEVENLABS_API_KEY:
        return []
    if _el_voices_cache and time.time() - _el_voices_cache[0] < 600:
        return _el_voices_cache[1]
    resp = await http.get("https://api.elevenlabs.io/v1/voices", headers={"xi-api-key": ELEVENLABS_API_KEY})
    resp.raise_for_status()
    voices = []
    for v in resp.json().get("voices", []):
        labels = v.get("labels") or {}
        extra = ", ".join(x for x in (labels.get("accent"), labels.get("age"), labels.get("description")) if x)
        voices.append({
            "id": f"el:{v['voice_id']}",
            "name": f"{v['name']} (ElevenLabs{', ' + extra if extra else ''})",
            "gender": labels.get("gender", ""),
        })
    # Male voices first: most RDR2 lines are spoken by men.
    voices.sort(key=lambda v: (v["gender"] != "male", v["name"]))
    _el_voices_cache = (time.time(), voices)
    return voices


async def synthesize_edge(text: str, voice: str, rate: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return bytes(audio)


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "model": MODEL,
        "tts": "azure" if AZURE_SPEECH_KEY else "edge",
        "elevenlabs": bool(ELEVENLABS_API_KEY),
    }


@app.get("/api/voices")
async def voices():
    """Server voices the phone can choose from (in addition to its own built-in voice)."""
    result = []
    try:
        result += await elevenlabs_voices()
    except Exception as exc:  # noqa: BLE001
        log.exception("ElevenLabs voices failed")
        result.append({"id": "", "name": f"ElevenLabs: ошибка ({exc})", "gender": ""})
    if AZURE_SPEECH_KEY:
        result += AZURE_VOICES
    return {"voices": result}


@app.post("/api/tts")
async def tts(text: str = Form(...), voice: str = Form(DEFAULT_VOICE), rate: str = Form("+10%")):
    """Plain text -> speech. Used by the 'test sound' button."""
    audio = await synthesize(text, voice, rate)
    return {"status": "new", "text": text, "audio": base64.b64encode(audio).decode()}


def speaker_role(speaker: str, gender: str) -> str:
    """'arthur' | 'female' | 'male' (unknown speakers count as male: most of RDR2's cast).
    Arthur only when the speaker label itself is Arthur ("Артур", "Артур Морган"), never because
    his name appears somewhere inside the line."""
    name = re.sub(r"\s+", " ", clean_speaker(speaker).lower().replace("ё", "е"))
    if name.startswith(("артур", "arthur")) or name in ("морган", "артур морган", "arthur morgan"):
        return "arthur"
    if gender == "female":
        return "female"
    return "male"


@app.post("/api/frame")
async def frame(
    image: UploadFile = File(...),
    last_text: str = Form(""),                  # legacy: the last spoken line
    recent: str = Form("[]"),                   # JSON list of recently spoken lines
    voice: str = Form(DEFAULT_VOICE),            # legacy single voice
    voice_arthur: str = Form(""),
    voice_male: str = Form(""),
    voice_female: str = Form(""),
    rate: str = Form("+10%"),
):
    t0 = time.perf_counter()
    image_bytes = await image.read()
    media_type = image.content_type if image.content_type in ("image/jpeg", "image/png", "image/webp") else "image/jpeg"

    try:
        found = await ocr(image_bytes, media_type)
    except Exception as exc:  # noqa: BLE001
        log.exception("OCR failed")
        return JSONResponse({"error": f"ocr: {exc}"}, status_code=502)
    t_ocr = time.perf_counter() - t0
    ocr_ms = round(t_ocr * 1000)

    if not found:
        return {"status": "empty", "ocr_ms": ocr_ms, "lines": []}

    try:
        spoken = [str(x) for x in json.loads(recent) if x] if recent else []
    except (json.JSONDecodeError, TypeError):
        spoken = []
    if last_text:
        spoken.append(last_text)

    # Keep only lines that haven't been voiced yet (several can be on screen at once: top to bottom).
    new_lines = []
    for ln in found:
        if any(is_same_line(ln["text"], old) for old in spoken + [x["text"] for x in new_lines]):
            continue
        new_lines.append(ln)
    if not new_lines:
        return {"status": "same", "ocr_ms": ocr_ms, "lines": [], "texts": [x["text"] for x in found]}

    voices = {"arthur": voice_arthur, "male": voice_male, "female": voice_female}
    for ln in new_lines:
        ln["role"] = speaker_role(ln["speaker"], ln["gender"])
        ln["voice"] = voices[ln["role"]] or voice

    async def voice_line(ln: dict) -> dict:
        if ln["voice"] == "device":  # the phone speaks it with its built-in voice
            return ln
        audio = await synthesize(ln["text"], ln["voice"], rate)
        return {**ln, "audio": base64.b64encode(audio).decode()}

    try:
        voiced = await asyncio.gather(*(voice_line(ln) for ln in new_lines))
    except Exception as exc:  # noqa: BLE001
        log.exception("TTS failed")
        return JSONResponse({"error": f"tts: {exc}", "text": new_lines[0]["text"]}, status_code=502)
    total_ms = round((time.perf_counter() - t0) * 1000)

    for ln in voiced:
        log.info("[%s/%s] %s  (ocr %d ms, total %d ms)", ln["speaker"] or "-", ln["role"], ln["text"], ocr_ms, total_ms)
    return {"status": "new", "ocr_ms": ocr_ms, "total_ms": total_ms, "lines": voiced,
            "texts": [x["text"] for x in found]}


# Frontend (must be mounted after the API routes).
app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "frontend", html=True), name="frontend")
