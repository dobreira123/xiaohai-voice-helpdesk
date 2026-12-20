"""Record the demo of Xiao Hai Voice (screen + timeline), so the demo video can be made again by anyone.

What it does (run it while app.py is running on http://127.0.0.1:7860):
  1. makes the guest's spoken questions with edge-tts (SYNTHETIC voices, clearly labelled in the video),
  2. opens the real app in a browser (Playwright), uploads each recording, presses "Ask by voice",
     waits for the spoken answer, and records the screen,
  3. saves screenshots, Xiao Hai's answer audio and a timeline (when each sound must play in the video),
  4. makes the English narration with edge-tts.
make_video.py then puts the screen recording, the sounds and the subtitles together.

    pip install playwright edge-tts && playwright install --with-deps chromium
    python demo/record_demo.py
"""
import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import edge_tts
from playwright.sync_api import sync_playwright

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import voice                                                         # the same text-to-speech as the app

URL = os.getenv("APP_URL", "http://127.0.0.1:7860")
OUT = Path(__file__).resolve().parent / "out"
GUEST_VOICE = {"zh": "zh-TW-YunJheNeural", "en": "en-US-GuyNeural"}     # the "guest" (synthetic)
NARRATOR = "en-US-AndrewNeural"                                          # the narrator (synthetic)

SCENES = [
    # (id, language, what the guest says, short English caption)
    ("rule", "zh", "入住當天如果颱風停班停課，訂金可以退嗎？",
     "Guest asks (Chinese): If a typhoon comes on my check-in day, can I get my deposit back?"),
    ("price", "en", "How much are two nights in the Seaview Double Room on weekdays?",
     "Guest asks: How much are two nights in the Seaview Double Room on weekdays?"),
    ("book", "zh", "我想訂一間雙床房，一月十五日入住兩晚，兩個人，名字王小明，電話零九一二三四五六七八。",
     "Guest (Chinese): Book a Twin Room, Jan 15, 2 nights, 2 people, Wang Xiao-Ming, phone 0912345678."),
    ("yes", "zh", "對，確認預訂。", "Guest (Chinese): Yes, please book it."),
    ("off", "en", "What is the weather in Kaohsiung tomorrow?", "Guest asks: What is the weather in Kaohsiung tomorrow?"),
]

NARRATION = {
    "intro": "This is Xiao Hai Voice, a voice help desk for a small guesthouse on Cijin Island in Kaohsiung. "
             "Guests can speak or type in Chinese or English. All voices in this video are synthetic, made with "
             "edge-tts, and all the data is made up.",
    "how": "Here is how it works. Whisper turns the guest's voice into text on the GPU. A Gemini model with tool "
           "calling chooses the right tool: the database for rooms and prices, a RAG search for the long house "
           "rules, and booking tools that write to SQLite only after the guest says yes. Then edge-tts reads the "
           "answer aloud.",
    "results": "In my tests, Whisper kept the key words of all twelve spoken questions, and the agent chose the "
               "right tool for all twelve. The hardest part was Chinese homophones: at first Whisper heard three "
               "nights as three bowls, and two nights as twenty thousand. A small cleaning step in code fixed this, "
               "and the program also fixes a booking date that is said without a year.",
    "end": "Thank you for watching. The code, the tests and the README are on GitHub.",
}


async def _tts(text, voice, path):
    await edge_tts.Communicate(text, voice).save(str(path))


def tts(text, voice, path):  # noqa: F811 (voice here is the name of an edge-tts voice)
    """edge-tts sometimes returns no audio for a moment: try again, then use another voice."""
    fallback = "en-US-AriaNeural" if voice.startswith("en") else "zh-TW-HsiaoYuNeural"
    for attempt in range(4):
        try:
            asyncio.run(_tts(text, voice if attempt < 3 else fallback, path))
            return
        except Exception as error:
            print("edge-tts retry:", voice, str(error)[:80])
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"edge-tts failed for: {text}")


def seconds_of(path):
    """Length of a sound file. edge-tts MP3 files have no length in their header, so we decode the whole file."""
    log = subprocess.run(["ffmpeg", "-nostdin", "-i", str(path), "-f", "null", "-"], capture_output=True, text=True).stderr
    times = re.findall(r"time=(\d+):(\d+):([\d.]+)", log)
    if not times:
        return 0.0
    h, m, sec = times[-1]
    return int(h) * 3600 + int(m) * 60 + float(sec)


def narration_only():
    """python demo/record_demo.py --narration: make only the narration again (after changing its text)."""
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    for key, text in NARRATION.items():
        tts(text, NARRATOR, OUT / "audio" / f"narration_{key}.mp3")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "audio").mkdir(parents=True)
    (OUT / "shots").mkdir()
    for key, text in NARRATION.items():
        tts(text, NARRATOR, OUT / "audio" / f"narration_{key}.mp3")
    for scene, lang, text, _ in SCENES:
        tts(text, GUEST_VOICE[lang], OUT / "audio" / f"guest_{scene}.mp3")

    timeline = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1,
                                      record_video_dir=str(OUT), record_video_size={"width": 1440, "height": 900})
        page = context.new_page()
        start = time.time()
        page.goto(URL)
        page.wait_for_selector("#ask_voice", timeout=60000)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "shots" / "00_start.png"))
        # Xiao Hai's messages in the chat (the greeting is the first one); the selector differs between Gradio versions
        bot = next(sel for sel in ('#chatbot [data-testid="bot"]', '#chatbot .bot', '#chatbot .message.bot',
                                   '#chatbot [class*="bot"]') if page.locator(sel).count() >= 1)
        print("bot messages:", bot)

        for n, (scene, lang, text, caption) in enumerate(SCENES, 1):
            guest = OUT / "audio" / f"guest_{scene}.mp3"
            before = page.inner_text("#timing")
            page.locator("#mic input[type=file]").set_input_files(str(guest))
            page.wait_for_timeout(1200)
            # In the video the guest's voice plays now, while the recording is loaded; then "Ask by voice" is pressed.
            timeline.append({"t": time.time() - start, "kind": "guest", "file": guest.name, "caption": caption})
            page.wait_for_timeout(int(seconds_of(guest) * 1000) + 400)
            n_bot = page.locator(bot).count()
            page.click("#ask_voice")
            t_click = time.time() - start
            # wait for a NEW answer from Xiao Hai and for the "Time" line of this answer (no "processing" left)
            page.wait_for_function("""([n, sel]) => {
                const bots = document.querySelectorAll(sel);
                const t = document.querySelector('#timing');
                return bots.length > n && t && t.innerText.includes('speak') && !document.body.innerText.includes('processing |');
            }""", arg=[n_bot, bot], timeout=180000)
            t_answer = time.time() - start
            answer_text = page.locator(bot).last.inner_text()
            # The app read this text aloud with voice.speak(); we make the same sound for the video.
            answer = OUT / "audio" / f"answer_{scene}.mp3"
            made, _ = voice.speak(answer_text)
            if made is None:
                raise RuntimeError("edge-tts could not read the answer aloud; run the script again")
            shutil.copy(made, answer)
            timeline.append({"t": t_answer, "kind": "answer", "file": answer.name, "click": t_click,
                             "heard": page.inner_text("#heard"), "answer_text": answer_text,
                             "timing": page.inner_text("#timing")})
            page.wait_for_timeout(int(seconds_of(answer) * 1000) + 800)
            page.screenshot(path=str(OUT / "shots" / f"{n:02d}_{scene}.png"))

        page.get_by_role("tab", name="Bookings 訂房資料表").click()
        page.wait_for_timeout(2500)
        timeline.append({"t": time.time() - start, "kind": "bookings"})
        page.screenshot(path=str(OUT / "shots" / "09_bookings.png"))
        page.wait_for_timeout(5000)
        timeline.append({"t": time.time() - start, "kind": "end"})
        video_path = page.video.path()
        context.close()
        browser.close()
    shutil.move(video_path, OUT / "screen.webm")
    (OUT / "timeline.json").write_text(json.dumps({"scenes": SCENES, "narration": NARRATION, "events": timeline},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(timeline, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    narration_only() if "--narration" in sys.argv else main()
