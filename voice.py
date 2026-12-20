"""The voice of Xiao Hai: speech to text (Whisper) and text to speech (edge-tts).

    listen(audio_file)  -> (text, language, seconds)   faster-whisper, runs on your own computer or Colab GPU
    speak(text, lang)   -> (mp3_file, seconds)         edge-tts (Microsoft neural voices, free, needs internet)

Both are kept small on purpose, so that the agent in app.py does not change: a spoken question becomes
text, the agent answers in text, and the answer is read aloud.
"""

import asyncio
import os
import re
import tempfile
import time

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")      # tiny / base / small / medium / large-v3
VOICES = {
    "zh": os.getenv("VOICE_ZH", "zh-TW-HsiaoChenNeural"),   # a Taiwanese Mandarin female voice
    "en": os.getenv("VOICE_EN", "en-US-AvaNeural"),
}
# Words that Whisper should expect. This "prompt" makes names and room types come out right more often.
WHISPER_HINT = ("旗津海景民宿，小海。標準雙人房、海景雙人房、雙床房、三人房、家庭四人房、和室六人房、背包客床位。"
                "訂房、取消、訂金、颱風、早餐、寵物。訂房編號 B1003，電話末四碼 0917。"
                "Cijin Seaview Guesthouse, Twin Room, Family Room, booking B1003.")

_whisper = None
_to_traditional = None


def _load_whisper(device=None):
    """Load Whisper once. WHISPER_DEVICE=cuda/cpu chooses the device; by default the GPU is used if there is one."""
    global _whisper
    if _whisper is None or device:
        from faster_whisper import WhisperModel
        if device is None:
            device = os.getenv("WHISPER_DEVICE", "")
        if not device:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        _whisper = WhisperModel(WHISPER_MODEL, device=device, compute_type="float16" if device == "cuda" else "int8")
    return _whisper


def _transcribe(audio):
    options = dict(beam_size=5, vad_filter=True, initial_prompt=WHISPER_HINT)
    try:
        segments, info = _load_whisper().transcribe(audio, **options)
        return "".join(s.text for s in segments), info.language
    except RuntimeError as error:
        # The GPU build of faster-whisper needs CUDA 12 libraries (cuBLAS, cuDNN). If they are missing,
        # we fall back to the CPU, which is slower but works everywhere.
        if not any(word in str(error).lower() for word in ("cublas", "cudnn", "cuda")):
            raise
        print("Whisper: GPU libraries not found, using the CPU instead.")
        segments, info = _load_whisper("cpu").transcribe(audio, **options)
        return "".join(s.text for s in segments), info.language


def _traditional(text):
    """Whisper often writes Chinese in Simplified characters; our guests read Traditional Chinese."""
    global _to_traditional
    if _to_traditional is None:
        try:
            from opencc import OpenCC
            _to_traditional = OpenCC("s2twp").convert
        except Exception:                          # opencc is optional
            _to_traditional = lambda t: t
    return _to_traditional(text)


CHINESE_DIGITS = str.maketrans("〇零一二三四五六七八九", "00123456789")


def clean_transcript(text):
    """Fix the things that Whisper writes in a way the tools cannot use.
    - spoken numbers in a row ("一零零三", "1 0 0 3") become one number ("1003")
    - "b 1003" / "B一零零三" becomes the booking number "B1003"
    """
    text = _traditional(text.strip())
    text = re.sub(r"[〇零一二三四五六七八九](?:[\s,，、-]*[〇零一二三四五六七八九]){2,}",   # 3+ digits read one by one
                  lambda m: re.sub(r"[\s,，、-]", "", m.group(0)).translate(CHINESE_DIGITS), text)
    text = re.sub(r"(?<!\d)\d(?:[ ,，、-]\d(?!\d)){2,}", lambda m: re.sub(r"\D", "", m.group(0)), text)  # "0 9 1 7"
    # "nights" (晚 wǎn) sounds like 萬 / 碗 (wàn / wǎn): after 住 + a number it can only mean nights
    text = re.sub(r"(住|連住|入住)\s*([0-9一二兩三四五六七八九十]+)\s*[萬碗挽]", r"\1\2晚", text)
    text = re.sub(r"\b[bB]\s*-?\s*(\d{4})\b", r"B\1", text)
    text = re.sub(r"[bB]\s*(\d{4})", r"B\1", text)
    return text


def load_audio(audio_file, rate=16000):
    """Read a recording as 16 kHz mono numbers between -1 and 1 (the input that Whisper expects).
    We use ffmpeg directly instead of faster-whisper's own reader (PyAV), because some PyAV versions break it.
    A .wav file (what the Gradio microphone records) is read without ffmpeg."""
    import subprocess
    import wave

    import numpy as np
    if str(audio_file).lower().endswith(".wav"):
        try:
            with wave.open(str(audio_file)) as w:
                channels, width, source_rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
                frames = w.readframes(w.getnframes())
            if width == 2:
                data = np.frombuffer(frames, np.int16).astype(np.float32) / 32768
                data = data.reshape(-1, channels).mean(axis=1)
                if source_rate != rate:                    # simple resampling to 16 kHz
                    n = int(len(data) * rate / source_rate)
                    data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data)
                return data.astype(np.float32)
        except wave.Error:
            pass
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(audio_file), "-f", "s16le",
                          "-ac", "1", "-ar", str(rate), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def listen(audio_file):
    """Speech to text. Returns (text, language code, seconds)."""
    if not audio_file:
        return "", "", 0.0
    start = time.time()
    text, language = _transcribe(load_audio(audio_file))
    return clean_transcript(text), language, time.time() - start


def speakable(text, max_chars=420):
    """Make an answer good to listen to: no Markdown signs, no links, not too long."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\|[-:| ]+\|", " ", text)                  # table lines
    text = re.sub(r"[*#`>|_]+", " ", text)
    text = re.sub(r"\(source[^)]*\)|（來源[^）]*）|（出處[^）]*）", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = max(text.rfind(p, 0, max_chars) for p in "。！？.!?")      # stop at the end of a sentence
    return text[: cut + 1] if cut > max_chars // 3 else text[:max_chars]


def language_of(text):
    return "zh" if re.search(r"[一-鿿]", text) else "en"


async def _save_speech(text, voice, path):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate="+5%").save(path)


def speak(text, language=None):
    """Text to speech. Returns (mp3 file or None, seconds)."""
    text = speakable(text or "")
    if not text:
        return None, 0.0
    start = time.time()
    path = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False).name
    voice = VOICES[language or language_of(text)]
    try:
        try:
            asyncio.get_running_loop()
            running = True                         # inside an event loop (a notebook, Playwright ...)
        except RuntimeError:
            running = False
        if running:                                # then run edge-tts in its own thread with its own loop
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(1) as pool:
                pool.submit(asyncio.run, _save_speech(text, voice, path)).result()
        else:
            asyncio.run(_save_speech(text, voice, path))
    except Exception as error:                     # no internet: the guest still gets the text answer
        print("edge-tts failed:", error)
        return None, time.time() - start
    return path, time.time() - start
