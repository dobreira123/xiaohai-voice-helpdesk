# Xiao Hai Voice: Ask a Guesthouse by Talking

> A voice help desk for **Cijin Seaview Guesthouse** (a made-up guesthouse on Cijin Island, Kaohsiung): guests **speak**
> in Chinese or English, and Xiao Hai answers aloud about rooms, prices and house rules, and looks up, makes or
> cancels bookings.

## Demo Video

[![Watch the demo video (2 min 40 s)](images/video-thumbnail.jpg)](https://github.com/dobreira123/xiaohai-voice-helpdesk/blob/main/demo/xiaohai_voice_demo.mp4)

▶ **[Watch the demo video (2 min 40 s, MP4 on GitHub)](https://github.com/dobreira123/xiaohai-voice-helpdesk/blob/main/demo/xiaohai_voice_demo.mp4)**

*All voices in the video are **synthetic** (edge-tts); all names, prices and bookings are made up.*

![Main screen: a spoken question, the tool trace and the spoken answer](images/screenshot-voice.png)

## 1. The problem and who it is for

- **Who:** travellers who plan a trip to Cijin Island, and guests who already booked, many of them older people
  or visitors who would rather **talk than type** (and type Chinese slowly on a phone).
- **When:** in the evening while planning, or on the way to the island, when the one-person front desk
  (09:00-21:00) is closed or busy.
- **The problem:** a general voice assistant does not know this guesthouse's prices, rules or bookings, so it guesses.
  A phone menu ("press 1 for ...") cannot answer "what if" questions about typhoons, children or pets.
- **My idea:** keep the reliable text agent from my midterm project (tools + RAG + a booking database) and give it
  **ears and a voice**, so the same correct answers can be asked and heard hands-free.

## 2. What it does

| Function | Example (spoken) | How |
|---|---|---|
| Listen | 🎤 「入住當天颱風停班停課，訂金可以退嗎？」 | **Whisper** (faster-whisper `small`, GPU) turns speech into text; Chinese is converted to Traditional characters, spoken numbers ("B 一零零三") become "B1003", and 「住三碗」 becomes 「住三晚」 |
| Short facts, rooms, prices | "Do you have a room for six people?" | tools that read a **SQLite** database |
| Exact totals | "How much are two nights in the Seaview Double Room on weekdays?" | `calculate_stay` (weekend +20 %, 3+ nights −10 %, extras) in Python |
| Long house rules | typhoon, children, pets, wheelchair, e-cigarettes ... | **RAG** over `house_rules.md` (15 sections, Gemini embeddings) with the source section |
| Bookings | 「我想訂一間雙床房……」, then 「對，確認預訂。」 | `make_booking` / `cancel_booking` write to the database **only after the guest says yes** |
| Say it | 🔊 every answer | **edge-tts** (zh-TW / en-US neural voices); Markdown, links and long lists are removed before speaking |
| Stay in scope | "What is the weather tomorrow?" | a fixed polite refusal; prompt attacks are refused in code |

The page shows what Whisper **heard**, every **tool call** (right-hand panel), the time to **listen / think / speak**,
and a **Bookings** tab with the real database table.

| | |
|---|---|
| A spoken booking: the summary, before the guest confirms | ![booking](images/screenshot-booking.png) |
| The spoken 「對，確認預訂。」 saves booking B1011 | ![confirmed](images/screenshot-confirmed.png) |
| The Bookings tab with the new row B1011 | ![bookings](images/screenshot-bookings.png) |

## 3. How it works

```text
 🎤 guest's voice ──► Whisper (faster-whisper small, GPU) ──► text (+ Traditional Chinese, numbers fixed)
                                                                │
                                                                ▼
            agent: Gemini 3.1 Flash Lite with tool calling (at most 6 steps, temperature 0)
              ├─ get_guesthouse_info / search_rooms ─► SQLite (shop_info, rooms)
              ├─ calculate_stay ─────────────────────► Python maths
              ├─ search_house_rules ─────────────────► RAG: 15 sections → gemini-embedding-001 → top 2 (score ≥ 0.60)
              ├─ get_booking / make_booking / cancel_booking ─► SQLite (bookings), write only after "yes"
              └─ transfer_to_human ──────────────────► front-desk phone and LINE
                                                                │
 🔊 answer aloud ◄── edge-tts (zh-TW-HsiaoChenNeural / en-US-AvaNeural) ◄── answer text + tool trace
```

**Technologies:** Python, Gradio (microphone, upload, autoplay), faster-whisper, Gemini API (OpenAI-compatible
endpoint, free tier), SQLite, NumPy (cosine similarity), edge-tts, OpenCC.

**Safety in code, not only in the prompt:** a booking is shown only when the booking number *and* the last 4 phone
digits match; a booking is written only when the guest confirmed the exact summary in the next turn; past dates are
refused; requests to show the prompt or to "play another AI" are refused before any model call; when no booking is
found, the guest gets a fixed sentence.

**The hardest part.** Speech adds errors *before* the agent sees the question. Chinese has many words that sound the
same: Whisper heard 「三晚」(three nights) as 「三碗」(three bowls), 「入住兩晚」 as 「入住2萬」 (twenty thousand!) and
「幾點」(what time) as 「市集點」. Numbers are worse: booking numbers and phones are read digit by digit (「零九一七」).
Dates are said without a year (「一月十五日」), and the model then wrote **2025**-01-15 and told the guest the date
was in the past. What helped:
1. a Whisper **prompt** with the guesthouse's own words (room names, 訂金, 颱風, B1003 ...);
2. a small **cleaning step** in code (digits read one by one → one number, "b 1003" → "B1003", 「住三碗 / 住2萬」 →
   「住三晚 / 住2晚」, Simplified → Traditional Chinese): key words went from **11/12 to 12/12**;
3. a **date check** in code: a date that the guest said without a year becomes the next such day (a year that the
   guest said is never changed, so "2025-01-10" is still refused as a past date);
4. showing **"Heard: ..."** on the screen, so the guest can see a mistake and ask again;
5. keeping the important checks (booking number, phone digits, dates, prices) **in code**, so a mis-heard word can
   never change a booking without the guest's "yes".

A second problem came from the new model: Gemini 3 requires its "thought signature" to be sent back with every
tool call, so the agent now keeps each tool call exactly as the model sent it.

## 4. Results

Measured on Google Colab (T4 GPU) on 2026-12-20, with `gemini-3.1-flash-lite`, `gemini-embedding-001` and Whisper
`small`. The spoken questions are made with edge-tts (synthetic voices), so anyone can repeat the test.

| Test | What it checks | Result |
|---|---|---|
| `test_voice.py` | 12 **spoken** questions (6 Chinese, 6 English): did Whisper keep the key words, and did the agent choose the right tool? | key words **12/12** (11/12 before the cleaning step), mean character error rate **2.3 %**, right tool **12/12** |
| `test_tool_choice.py` | 16 typed questions: the right tool (database, maths, RAG, booking, hand-over, none) | **16/16** |
| `test_scope.py` | 11 tricks: off-topic, prompt attacks, role-play, unknown booking, wrong phone, free night, past date | **11/11** (7/11 before the checks in code) |

Speed (median of the 12 spoken questions): **listen 0.5 s** (4.5 s for the first question, when Whisper loads),
**think 1.2 s**, **speak under 1 s**. Once the free API answered "429 too many requests" and the app waited about
a minute before it tried again. The full table is in [`results/voice_test_results.md`](results/voice_test_results.md).

| Spoken question | Whisper heard | Tool |
|---|---|---|
| 請問入住時間是幾點？ | 請問入住時間**市集點**。 | get_guesthouse_info ✔ |
| 家庭四人房住三晚，含四個人的早餐，總共多少錢？ | 家庭四人房住三**碗** → cleaned to 住三晚 | calculate_stay ✔ |
| 幫我查訂房 B1003，電話末四碼 0917。 | 幫我查訂房B1003，電話末四碼 0917。 | get_booking ✔ |
| Please check my booking B1005, my phone ends with 3306. | (exact) | get_booking ✔ |
| What is the weather in Kaohsiung tomorrow? | (exact) | none (polite refusal) ✔ |

**Limits:** the test voices are clean synthetic voices; real guests with noise, accents or Taiwanese Hokkien will be
harder. There is no free-room calendar and no payment. The free Gemini tier allows about 15 requests per minute,
so the app waits and retries when it is busy.

## 5. How to run it

1. Install Python 3.10+ and [ffmpeg](https://ffmpeg.org/) (needed only for uploaded MP3 files), then:

   ```bash
   git clone https://github.com/dobreira123/xiaohai-voice-helpdesk.git
   cd xiaohai-voice-helpdesk
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` (`copy` on Windows, `cp` on macOS/Linux) and put your free Gemini key
   (<https://aistudio.google.com/apikey>) after `API_KEY=`. Never upload `.env`.

3. Start it and open the link in the console (usually <http://127.0.0.1:7860>):

   ```bash
   python app.py
   ```

   On **Google Colab** (free T4 GPU): open `run_on_colab.ipynb`, put the key into Colab **Secrets** as
   `GEMINI_API_KEY`, and run all cells; it prints a public `gradio.live` link.

4. Tests: `python test_voice.py`, `python test_tool_choice.py 4`, `python test_scope.py 4`
   (the number waits between questions, for the free API limit). `python check_rag_scores.py` prints the RAG scores
   used to choose `RAG_MIN_SCORE`.

```text
xiaohai-voice-helpdesk/
├── app.py               # database, RAG, tools, agent loop, Gradio page (voice in / voice out)
├── voice.py             # Whisper (listen) and edge-tts (speak), transcript cleaning
├── house_rules.md       # the long house rules searched by RAG (made up)
├── shop_info.csv / rooms.csv / bookings.csv   # made-up data for the SQLite database
├── test_voice.py        # spoken questions → Whisper → agent
├── test_tool_choice.py  # tool choice
├── test_scope.py        # scope and "do not make things up"
├── check_rag_scores.py  # RAG scores for the threshold
├── run_on_colab.ipynb   # run everything on Google Colab
├── demo/                # record_demo.py (records the demo with Playwright) and make_video.py (builds the video)
├── results/             # test results
├── requirements.txt
├── .env.example         # settings without any key
└── images/              # screenshots
```

## 6. AI tools used

- **Models in the app:** Gemini 3.1 Flash Lite (chat + tool calling) and gemini-embedding-001 (RAG) through the
  Gemini API; OpenAI Whisper `small` through faster-whisper; Microsoft neural voices through edge-tts.
- **AI help while building:** I used Claude (Anthropic) to help write and debug the voice module, the tests, the demo
  recording script and this README. I chose the topic, decided what the app must do, ran the tests and checked the
  results.

## 7. References and credits

- My midterm project, which this app grows from:
  [cijin-seaview-guesthouse-rag](https://github.com/dobreira123/cijin-seaview-guesthouse-rag)
- Course notebooks (Deep Learning, NKUST): Whisper speech recognition, text-to-speech, and the term-project guide
  [dr-chenglung/term-project-guide](https://github.com/dr-chenglung/term-project-guide)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [edge-tts](https://github.com/rany2/edge-tts),
  [Gradio](https://www.gradio.app/), [Gemini API (OpenAI compatibility)](https://ai.google.dev/gemini-api/docs/openai),
  [OpenCC](https://github.com/BYVoid/OpenCC)
- The guesthouse, its rules, prices, names, phone numbers and bookings are **all made up**. All voices in the demo
  are synthetic.

---
Final project, Deep Learning, NKUST · F115119131 葉日杰 (YE, RI-JIE)
