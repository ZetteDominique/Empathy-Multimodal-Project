"""Natural female neural Text-to-Speech via edge-tts with local MP3 disk caching.

Generates human-sounding female voice clips (e.g., en-US-AvaNeural, en-PH-RosaNeural)
and caches them under static/tts_cache/ so repeated lines play with 0ms latency and
work completely offline in the lab. Free, no API key required.
"""
import asyncio
import hashlib
from pathlib import Path

try:
    import edge_tts  # type: ignore
except ImportError:  # pragma: no cover
    edge_tts = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TTS_CACHE_DIR = PROJECT_ROOT / "static" / "tts_cache"

FEMALE_VOICES = {
    "en-US-AvaNeural": "Ava (Warm US Female)",
    "en-US-AriaNeural": "Aria (Expressive US Female)",
    "en-US-JennyNeural": "Jenny (Friendly US Female)",
    "en-PH-RosaNeural": "Rosa (Filipino English Female)",
}
DEFAULT_VOICE = "en-US-AvaNeural"

_inflight_locks: dict[str, asyncio.Lock] = {}


def cache_path_for(text: str, voice: str = DEFAULT_VOICE, rate: str = "+0%") -> Path:
    key = hashlib.sha1(f"{voice}|{rate}|{text.strip()}".encode("utf-8")).hexdigest()[:16]
    return TTS_CACHE_DIR / f"{key}.mp3"


async def synthesize_to_url(
    text: str,
    voice: str = DEFAULT_VOICE,
    rate: str = "+0%",
    timeout_sec: float = 8.0,
) -> str | None:
    """Return '/static/tts_cache/<hash>.mp3' for `text`, synthesizing & caching on first call.

    Returns None if edge-tts is unavailable or offline (caller falls back to browser female TTS).
    """
    clean = (text or "").strip()
    if not clean:
        return None
    if voice not in FEMALE_VOICES:
        voice = DEFAULT_VOICE

    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = cache_path_for(clean, voice, rate)
    if target.exists() and target.stat().st_size > 256:
        return f"/static/tts_cache/{target.name}"

    if edge_tts is None:
        return None

    lock = _inflight_locks.setdefault(target.name, asyncio.Lock())
    async with lock:
        if target.exists() and target.stat().st_size > 256:
            return f"/static/tts_cache/{target.name}"
        tmp = target.with_suffix(".tmp.mp3")
        try:
            comm = edge_tts.Communicate(clean, voice=voice, rate=rate)
            await asyncio.wait_for(comm.save(str(tmp)), timeout=timeout_sec)
            if tmp.exists() and tmp.stat().st_size > 256:
                tmp.replace(target)
                return f"/static/tts_cache/{target.name}"
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            return None
    return None
