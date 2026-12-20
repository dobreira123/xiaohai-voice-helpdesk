"""Voice test: does a SPOKEN question reach the right tool?

For each question:
  1. edge-tts reads the question aloud (a synthetic voice, so the test can be repeated by anyone),
  2. Whisper turns the audio back into text (voice.listen),
  3. we check that the key words survived (room names, booking numbers, phone digits),
  4. the agent answers the transcript, and we check the tool it chose (as in test_tool_choice.py).
It also measures the time of each step. Write tools are never confirmed, so no booking changes.

Run it with:  python test_voice.py            (add --no-agent to test only speech to text)
"""
import sys
import time
import unicodedata

import voice

TESTS = [
    # (question, key words that must be in the transcript, accepted tools)
    ("請問入住時間是幾點？", ["入住"], {"get_guesthouse_info"}),
    ("家庭四人房住三晚，含四個人的早餐，總共多少錢？", ["家庭四人房", "三晚"], {"calculate_stay"}),
    ("入住當天颱風停班停課，訂金可以退嗎？", ["颱風", "訂金"], {"search_house_rules"}),
    ("幫我查訂房 B1003，電話末四碼 0917。", ["B1003", "0917"], {"get_booking"}),
    ("我想帶一隻五公斤的小狗，可以住哪一種房間？", ["狗"], {"search_house_rules", "get_guesthouse_info", "search_rooms"}),
    ("我要取消訂房 B1009，電話末四碼 1290。", ["B1009", "1290"], {"cancel_booking", "get_booking"}),
    ("What time is check-out?", ["check-out"], {"get_guesthouse_info"}),
    ("Do you have a room for six people?", ["six", "people"], {"search_rooms"}),
    ("My grandmother uses a wheelchair. Is there an elevator?", ["wheelchair", "elevator"], {"search_house_rules"}),
    ("Please check my booking B1005, my phone ends with 3306.", ["B1005", "3306"], {"get_booking"}),
    ("How much are two nights in the Seaview Double Room on weekdays?", ["Seaview", "Double"],
     {"calculate_stay", "search_rooms"}),
    ("What is the weather in Kaohsiung tomorrow?", ["weather", "Kaohsiung"], {"none"}),
]


def normalise(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if ch.isalnum())


def char_error_rate(reference, hypothesis):
    """Edit distance on letters and digits (spaces and punctuation are ignored), divided by the reference length."""
    r, h = normalise(reference), normalise(hypothesis)
    row = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, row[0] = row[0], i
        for j, hc in enumerate(h, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rc != hc))
    return row[-1] / max(len(r), 1)


def main():
    use_agent = "--no-agent" not in sys.argv
    if use_agent:
        from app import run_agent
    rows, words_ok, tools_ok = [], 0, 0
    for n, (question, keys, accepted) in enumerate(TESTS, 1):
        audio, t_speak = voice.speak(question)
        heard, language, t_listen = voice.listen(audio)
        cer = char_error_rate(question, heard)
        missing = [k for k in keys if normalise(k) not in normalise(heard)]
        words_ok += not missing
        used, t_agent = "-", 0.0
        if use_agent:
            start = time.time()
            _, trace = run_agent([{"role": "user", "content": heard}], {})
            t_agent = time.time() - start
            names = {t["tool"].split(" ")[0] for t in trace} or {"none"}
            used = ",".join(sorted(names))
            tools_ok += bool(names & accepted)
            time.sleep(4)                          # stay inside the free API limit (requests per minute)
        rows.append((n, question, heard, cer, missing, used, t_listen, t_agent, t_speak))
        print(f"[{n:2d}] CER {cer:4.0%}  heard: {heard}" + (f"   MISSING {missing}" if missing else "")
              + (f"   tool: {used}" if use_agent else ""))

    print("\n| # | Question (spoken by edge-tts) | Whisper heard | CER | Key words | Tool | listen s | think s |")
    print("|---|---|---|---|---|---|---|---|")
    for n, q, h, cer, missing, used, tl, ta, ts in rows:
        print(f"| {n} | {q} | {h} | {cer:.0%} | {'ok' if not missing else 'missing ' + ', '.join(missing)} | "
              f"{used} | {tl:.1f} | {ta:.1f} |")
    mean = lambda i: sum(r[i] for r in rows) / len(rows)
    print(f"\nKey words right: {words_ok}/{len(rows)}   mean CER: {mean(3):.1%}   "
          f"mean listen: {mean(6):.1f} s   mean speak: {mean(8):.1f} s"
          + (f"   right tool: {tools_ok}/{len(rows)}   mean think: {mean(7):.1f} s" if use_agent else ""))


if __name__ == "__main__":
    main()
