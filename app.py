"""
Озвучка тексту для YouTube (українською) на базі edge-tts.
Веб-додаток на Streamlit: вставляєте текст -> отримуєте MP3 + субтитри SRT.
"""

import asyncio
import io
import os
import re
import time

import edge_tts
import streamlit as st
from pydub import AudioSegment

# ---------------- Налаштування ----------------

VOICES = {
    "Поліна (жіночий)": "uk-UA-PolinaNeural",
    "Остап (чоловічий)": "uk-UA-OstapNeural",
}
MAX_CHUNK = 1500          # максимум знаків в одному запиті
CONCURRENCY = 3           # скільки шматків озвучувати одночасно
MAX_CHARS = 200_000       # ліміт на один текст (~3-4 год аудіо)
SUB_MAX_CHARS = 84        # максимальна довжина одного субтитру (2 рядки)


def get_password():
    try:
        if "APP_PASSWORD" in st.secrets:
            return str(st.secrets["APP_PASSWORD"]).strip()
    except Exception:
        pass
    return os.getenv("APP_PASSWORD", "").strip()


# ---------------- Розбиття тексту ----------------

def split_text(text: str):
    """Повертає список (шматок_тексту, кінець_абзацу: bool)."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks = []
    for para in paragraphs:
        pieces = []
        if len(para) <= MAX_CHUNK:
            pieces = [para]
        else:
            sentences = re.split(r"(?<=[.!?…])\s+", para)
            cur = ""
            for s in sentences:
                # дуже довге речення без розділових знаків ріжемо по пробілах
                while len(s) > MAX_CHUNK:
                    cut = s.rfind(" ", 0, MAX_CHUNK)
                    cut = cut if cut > 0 else MAX_CHUNK
                    if cur:
                        pieces.append(cur)
                        cur = ""
                    pieces.append(s[:cut].strip())
                    s = s[cut:].strip()
                if not s:
                    continue
                if cur and len(cur) + 1 + len(s) > MAX_CHUNK:
                    pieces.append(cur)
                    cur = s
                else:
                    cur = f"{cur} {s}".strip()
            if cur:
                pieces.append(cur)
        for i, piece in enumerate(pieces):
            chunks.append((piece, i == len(pieces) - 1))
    return chunks


# ---------------- Субтитри ----------------

def split_cue(start_ms, end_ms, text):
    """Ділить довге речення на кілька субтитрів, час — пропорційно довжині."""
    text = text.strip()
    if len(text) <= SUB_MAX_CHARS:
        return [(start_ms, end_ms, text)]
    parts, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > SUB_MAX_CHARS:
            parts.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        parts.append(cur)
    total = sum(len(p) for p in parts)
    cues, t = [], start_ms
    for p in parts:
        dur = (end_ms - start_ms) * len(p) / total
        cues.append((t, t + dur, p))
        t += dur
    return cues


def fmt_time(ms):
    ms = int(round(ms))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_srt(cues):
    lines = []
    for i, (a, b, t) in enumerate(cues, 1):
        lines += [str(i), f"{fmt_time(a)} --> {fmt_time(b)}", t, ""]
    return "\n".join(lines)


# ---------------- Озвучення ----------------

async def synth_chunk(text, voice, rate, pitch):
    """Озвучує один шматок. Повертає (mp3_bytes, [(start_ms, end_ms, text)])."""
    last_err = None
    for attempt in range(4):
        try:
            comm = edge_tts.Communicate(
                text, voice, rate=rate, pitch=pitch, boundary="SentenceBoundary"
            )
            audio, cues = bytearray(), []
            async for ev in comm.stream():
                if ev["type"] == "audio":
                    audio.extend(ev["data"])
                elif ev["type"] in ("SentenceBoundary", "WordBoundary"):
                    start = ev["offset"] / 10_000            # 100 нс -> мс
                    cues.append((start, start + ev["duration"] / 10_000, ev["text"]))
            if not audio:
                raise RuntimeError("порожня відповідь")
            return bytes(audio), cues
        except Exception as e:  # мережеві збої — пробуємо ще раз
            last_err = e
            await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"Не вдалося озвучити фрагмент: {last_err}")


async def synthesize(text, voice, rate, pitch, para_pause, on_progress):
    chunks = split_text(text)
    rate_s, pitch_s = f"{int(rate):+d}%", f"{int(pitch):+d}Hz"
    sem = asyncio.Semaphore(CONCURRENCY)
    done = 0

    async def worker(chunk_text):
        nonlocal done
        async with sem:
            res = await synth_chunk(chunk_text, voice, rate_s, pitch_s)
        done += 1
        on_progress(done / len(chunks), f"Озвучено {done} з {len(chunks)} фрагментів")
        return res

    results = await asyncio.gather(*(worker(c) for c, _ in chunks))

    on_progress(1.0, "Складаю аудіо…")
    full = AudioSegment.empty()
    all_cues = []
    for (chunk_text, end_para), (mp3, cues) in zip(chunks, results):
        seg = AudioSegment.from_file(io.BytesIO(mp3), format="mp3")
        offset = len(full)
        if not cues:  # запасний варіант, якщо сервіс не повернув таймінги
            cues = [(0, len(seg), chunk_text)]
        for a, b, t in cues:
            all_cues += split_cue(offset + a, offset + min(b, len(seg)), t)
        pause = int(para_pause * 1000) if end_para else 250
        full += seg + AudioSegment.silent(duration=pause, frame_rate=seg.frame_rate)

    buf = io.BytesIO()
    full.export(buf, format="mp3", bitrate="64k")
    return buf.getvalue(), to_srt(all_cues), len(full) / 1000


def text_stats(text):
    words = len(text.split())
    return f"{len(text):,} знаків · {words:,} слів · ≈ {words / 140:.0f} хв аудіо".replace(",", " ")


# ---------------- Інтерфейс ----------------

st.set_page_config(page_title="Озвучка для YouTube", page_icon="🎙️", layout="wide")

password = get_password()
if password and not st.session_state.get("authed"):
    st.title("🎙️ Озвучка для YouTube")
    entered = st.text_input("Пароль доступу", type="password")
    if entered:
        if entered == password:
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Неправильний пароль.")
    st.stop()

st.title("🎙️ Озвучка тексту для YouTube")
st.caption("Вставте сценарій і отримайте MP3 та субтитри (SRT). "
           "Кожен абзац (новий рядок) отримує паузу.")

left, right = st.columns([3, 2])
with left:
    text = st.text_area("Текст", height=420, max_chars=MAX_CHARS,
                        placeholder="Вставте сюди сценарій відео…")
    st.caption(text_stats(text.strip()))
with right:
    voice_name = st.selectbox("Голос", list(VOICES))
    rate = st.slider("Швидкість, %", -50, 50, 0, 5)
    pitch = st.slider("Висота голосу, Гц", -30, 30, 0, 2)
    para_pause = st.slider("Пауза між абзацами, с", 0.2, 2.0, 0.7, 0.1)
    preview = st.button("▶️ Прослухати зразок (перші 300 знаків)", use_container_width=True)
    go = st.button("🎧 Озвучити весь текст", type="primary", use_container_width=True)

voice = VOICES[voice_name]

if preview:
    sample = text.strip()[:300] or "Привіт! Так звучатиме озвучка вашого відео."
    with st.spinner("Озвучую зразок…"):
        try:
            mp3, _, _ = asyncio.run(synthesize(sample, voice, rate, pitch, 0.5, lambda *_: None))
            right.audio(mp3, format="audio/mp3")
        except Exception as e:
            st.error(f"Помилка: {e}")

if go:
    if not text.strip():
        st.warning("Вставте текст для озвучення.")
    else:
        bar = st.progress(0.0, text="Починаю…")
        t0 = time.time()
        try:
            mp3, srt, secs = asyncio.run(synthesize(
                text.strip(), voice, rate, pitch, para_pause,
                lambda frac, msg: bar.progress(min(frac, 1.0), text=msg)))
            stamp = time.strftime("%Y%m%d-%H%M%S")
            st.session_state.result = {
                "mp3": mp3, "srt": srt, "stamp": stamp,
                "info": f"✅ Готово: аудіо {int(secs) // 60} хв {int(secs) % 60} с, "
                        f"озвучено за {int(time.time() - t0)} с.",
            }
            bar.empty()
        except Exception as e:
            bar.empty()
            st.error(f"Помилка під час озвучення: {e}")

res = st.session_state.get("result")
if res:
    st.success(res["info"])
    st.audio(res["mp3"], format="audio/mp3")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Завантажити MP3", res["mp3"], f"ozvuchka-{res['stamp']}.mp3",
                       "audio/mpeg", use_container_width=True)
    c2.download_button("⬇️ Завантажити субтитри SRT", res["srt"].encode("utf-8"),
                       f"subtytry-{res['stamp']}.srt", "text/plain", use_container_width=True)
