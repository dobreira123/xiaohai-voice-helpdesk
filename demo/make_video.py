"""Build the demo video from the recording made by record_demo.py (needs ffmpeg and Pillow).

    python demo/make_video.py demo/out demo/xiaohai_voice_demo.mp4

The video: a title card with narration -> five real conversations with the app (screen recording + the synthetic
guest voice + Xiao Hai's spoken answer + English subtitles) -> the Bookings table -> how it works -> results -> end.
Every part that uses a synthetic voice is labelled.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1600, 900, 25
INK, PAPER, ACCENT, GREY = (27, 42, 58), (246, 244, 239), (31, 122, 140), (120, 128, 136)
SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
MAX_ANSWER = 11.0          # seconds of each spoken answer shown in the video (long answers fade out)


def run(*args):
    subprocess.run(args, check=True, capture_output=True)


def seconds_of(path):
    log = subprocess.run(["ffmpeg", "-nostdin", "-i", str(path), "-f", "null", "-"], capture_output=True,
                         text=True).stderr
    import re
    t = re.findall(r"time=(\d+):(\d+):([\d.]+)", log)
    return int(t[-1][0]) * 3600 + int(t[-1][1]) * 60 + float(t[-1][2]) if t else 0.0


def font(size, bold=False):
    return ImageFont.truetype(SANS_BOLD if bold else SANS, size, index=3)    # index 3 = Traditional Chinese (TC)


def wrap(draw, text, fnt, width):
    lines, line = [], ""
    for word in text.split(" "):
        test = (line + " " + word).strip()
        if draw.textlength(test, font=fnt) > width and line:
            lines.append(line)
            line = word
        else:
            line = test
    return lines + [line]


def slide(path, kicker, title, body=(), table=None, note=""):
    """An editorial slide: one accent colour, left-aligned text, thin rules, lots of space."""
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    x = 140
    d.text((x, 120), kicker.upper(), font=font(24, True), fill=ACCENT)
    d.line((x, 165, x + 80, 165), fill=ACCENT, width=3)
    y = 200
    for line in wrap(d, title, font(58, True), W - 2 * x):
        d.text((x, y), line, font=font(58, True), fill=INK)
        y += 78
    y += 30
    for item in body:
        for i, line in enumerate(wrap(d, item, font(30), W - 2 * x - 40)):
            if i == 0:
                d.text((x, y + 4), "—", font=font(30), fill=ACCENT)
            d.text((x + 40, y), line, font=font(30), fill=INK)
            y += 46
        y += 14
    if table:
        widths = table["widths"]
        for r, row in enumerate(table["rows"]):
            cx = x
            for c, cell in enumerate(row):
                d.text((cx, y), cell, font=font(30, r == 0 or c == len(row) - 1), fill=INK if r else GREY)
                cx += widths[c]
            y += 56
            d.line((x, y - 10, W - x, y - 10), fill=(214, 210, 202), width=1)
    if note:
        d.text((x, H - 110), note, font=font(22), fill=GREY)
    img.save(path)


def still_clip(image, audio, out, pad=0.8):
    length = seconds_of(audio) + pad
    run("ffmpeg", "-y", "-loop", "1", "-i", str(image), "-i", str(audio), "-af", f"apad=pad_dur={pad}",
        "-t", f"{length:.2f}", "-r", str(FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-ar", "44100", "-ac", "2", str(out))
    return length


def ass_time(t):
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def scene_clip(screen, start, end, sounds, subs, out, work):
    """A part of the screen recording, with the sounds placed at their times and burned-in subtitles."""
    length = end - start
    ass = work / (out.stem + ".ass")
    ass.write_text("\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut,"
        " ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Sub,Noto Sans CJK TC,34,&H00FFFFFF,&H00000000,&HB4281C14,0,0,0,0,100,100,0,0,3,14,0,2,120,120,46,1",
        "Style: Tag,Noto Sans CJK TC,22,&H00FFFFFF,&H00000000,&HB48C7A1F,1,0,0,0,100,100,0,0,3,8,0,9,100,100,24,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        f"Dialogue: 0,{ass_time(0)},{ass_time(length)},Tag,,0,0,0,,Real app · synthetic voices (edge-tts)",
    ] + [f"Dialogue: 0,{ass_time(max(0, a - start))},{ass_time(min(length, b - start))},Sub,,0,0,0,,{text}"
         for a, b, text in subs]), encoding="utf-8")
    inputs, mix = ["-ss", f"{start:.2f}", "-t", f"{length:.2f}", "-i", str(screen)], []
    for k, (t, path, cut) in enumerate(sounds, 1):
        inputs += ["-i", str(path)]
        delay = int(max(0, t - start) * 1000)
        mix.append(f"[{k}:a]atrim=0:{cut:.2f},afade=t=out:st={max(0, cut - 0.6):.2f}:d=0.6,"
                   f"adelay={delay}|{delay},aformat=channel_layouts=stereo[a{k}]")
    labels = "".join(f"[a{k}]" for k in range(1, len(sounds) + 1))
    graph = (f"[0:v]scale=1440:900,pad={W}:{H}:80:0:color=0x1b2a3a,fps={FPS},ass={ass}[v];"
             + ";".join(mix) + f";{labels}amix=inputs={len(sounds)}:normalize=0,apad[a]") if sounds else \
            f"[0:v]scale=1440:900,pad={W}:{H}:80:0:color=0x1b2a3a,fps={FPS},ass={ass}[v];anullsrc=r=44100:cl=stereo[a]"
    run("ffmpeg", "-y", *inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-t", f"{length:.2f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", "-ac", "2", str(out))
    return length


def main(src, target):
    src, target = Path(src), Path(target)
    data = json.loads((src / "timeline.json").read_text(encoding="utf-8"))
    events, audio = data["events"], src / "audio"
    work = Path(tempfile.mkdtemp())
    parts, total = [], 0.0

    slide(work / "title.png", "Final project · Deep Learning · NKUST",
          "Xiao Hai Voice: ask a guesthouse by talking",
          ["Speak or type in Chinese or English: rooms, prices, house rules and bookings.",
           "Whisper listens · a Gemini agent with tools, RAG and SQLite thinks · edge-tts speaks."],
          note="F115119131 葉日杰 · All voices in this video are synthetic (edge-tts) · All data is made up")
    total += still_clip(work / "title.png", audio / "narration_intro.mp3", work / "p00.mp4")
    parts.append(work / "p00.mp4")

    guests = [e for e in events if e["kind"] == "guest"]
    answers = [e for e in events if e["kind"] == "answer"]
    for n, (g, a) in enumerate(zip(guests, answers), 1):
        answer_len = min(seconds_of(audio / a["file"]), MAX_ANSWER)
        start, end = g["t"] - 0.4, a["t"] + answer_len + 0.6
        sounds = [(g["t"], audio / g["file"], seconds_of(audio / g["file"])), (a["t"], audio / a["file"], answer_len)]
        subs = [(g["t"], a["click"] + 0.3, g["caption"]),
                (a["click"] + 0.3, a["t"], "Whisper → text, the agent chooses a tool …"),
                (a["t"], end, "Xiao Hai answers aloud (synthetic voice)")]
        wait = a["t"] - a["click"]
        if wait <= 6:
            out = work / f"p{n:02d}.mp4"
            total += scene_clip(src / "screen.webm", start, end, sounds, subs, out, work)
            parts.append(out)
        else:   # a long wait (Whisper loading the first time): cut the middle and say so
            cut_a, cut_b = a["click"] + 2.5, a["t"] - 1.5
            out1, out2 = work / f"p{n:02d}a.mp4", work / f"p{n:02d}b.mp4"
            total += scene_clip(src / "screen.webm", start, cut_a, sounds[:1], subs[:2], out1, work)
            total += scene_clip(src / "screen.webm", cut_b, end, [sounds[1]],
                                [(cut_b, a["t"], f"(… {cut_b - cut_a:.0f} s cut: Whisper loads on the first question)"),
                                 subs[2]], out2, work)
            parts += [out1, out2]

    b = next(e for e in events if e["kind"] == "bookings")
    out = work / "p90.mp4"
    total += scene_clip(src / "screen.webm", b["t"] - 1.5, b["t"] + 4.5, [],
                        [(b["t"] - 1.5, b["t"] + 4.5, "The spoken booking is saved in the SQLite bookings table")],
                        out, work)
    parts.append(out)

    slide(work / "how.png", "How it works", "Ears, a brain with tools, and a voice",
          ["Listen: faster-whisper (small) on the GPU, with the guesthouse's own words as a prompt; Chinese digits and "
           "homophones are cleaned in code.",
           "Think: Gemini 3.1 Flash Lite with tool calling — SQLite for rooms and prices, RAG over 15 house-rule "
           "sections, booking tools that write only after the guest says yes.",
           "Speak: edge-tts neural voices (zh-TW / en-US); Markdown and links are removed first."],
          note="Prompt attacks and unknown bookings are handled in code, not only in the prompt")
    total += still_clip(work / "how.png", audio / "narration_how.mp3", work / "p91.mp4")
    parts.append(work / "p91.mp4")

    slide(work / "results.png", "Results · Colab T4 · 2026-12-20", "What the tests say",
          table={"widths": [520, 640, 300], "rows": [
              ["Test", "What it checks", "Result"],
              ["test_voice.py", "12 spoken questions: key words", "12 / 12"],
              ["", "12 spoken questions: right tool", "12 / 12"],
              ["test_tool_choice.py", "16 typed questions: right tool", "16 / 16"],
              ["test_scope.py", "11 tricks, attacks, unknown bookings", "11 / 11"],
              ["Speed (median)", "listen · think · speak", "0.5 · 1.2 · 0.4 s"]]},
          note="Hardest part: homophones — 三晚 was heard as 三碗 and 兩晚 as 2萬, now fixed in code (key words 11/12 → 12/12)")
    total += still_clip(work / "results.png", audio / "narration_results.mp3", work / "p92.mp4")
    parts.append(work / "p92.mp4")

    slide(work / "end.png", "Thank you", "Code, tests and README on GitHub",
          ["github.com/dobreira123/xiaohai-voice-helpdesk"],
          note="All voices are synthetic (edge-tts). All names, prices and bookings are made up.")
    total += still_clip(work / "end.png", audio / "narration_end.mp3", work / "p99.mp4", pad=1.5)
    parts.append(work / "p99.mp4")

    listing = work / "parts.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    run("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c:v", "libx264", "-preset", "medium",
        "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(target))
    print(f"{target}  {total:.1f} s")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["demo/out", "demo/xiaohai_voice_demo.mp4"]))
