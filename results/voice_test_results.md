# test_voice.py — results (Google Colab T4, 2026-12-20)

Whisper `small` (faster-whisper, GPU) · `gemini-3.1-flash-lite` · `gemini-embedding-001` · spoken questions made with edge-tts (synthetic).

| # | Question (spoken by edge-tts) | Whisper heard (after cleaning) | CER | Key words | Tool | listen s | think s |
|---|---|---|---|---|---|---|---|
| 1 | 請問入住時間是幾點？ | 請問入住時間市集點。 | 22% | ok | get_guesthouse_info | 4.5 | 0.8 |
| 2 | 家庭四人房住三晚，含四個人的早餐，總共多少錢？ | 家庭四人房住三晚,含四個人的早餐,總共多少錢? | 0% | ok | calculate_stay, search_rooms | 0.5 | 2.2 |
| 3 | 入住當天颱風停班停課，訂金可以退嗎？ | 入住當天颱風停班停課,訂金可以退嗎? | 0% | ok | search_house_rules | 0.5 | 1.2 |
| 4 | 幫我查訂房 B1003，電話末四碼 0917。 | 幫我查訂房B1003，電話末四碼 0917。 | 0% | ok | get_booking | 0.5 | 1.1 |
| 5 | 我想帶一隻五公斤的小狗，可以住哪一種房間？ | 我想帶一隻5公斤的小狗,可以住哪一種房間。 | 5% | ok | search_house_rules | 0.5 | 1.6 |
| 6 | 我要取消訂房 B1009，電話末四碼 1290。 | 我要取消訂房 B1009，電話末四碼 1290。 | 0% | ok | cancel_booking | 0.5 | 1.2 |
| 7 | What time is check-out? | What time is checkout? | 0% | ok | get_guesthouse_info | 0.4 | 0.8 |
| 8 | Do you have a room for six people? | Do you have a room for six people? | 0% | ok | search_rooms | 0.4 | 0.9 |
| 9 | My grandmother uses a wheelchair. Is there an elevator? | (exact) | 0% | ok | search_house_rules | 0.5 | 61.9* |
| 10 | Please check my booking B1005, my phone ends with 3306. | Please check my booking B1005. My phone ends with 3306. | 0% | ok | get_booking | 0.5 | 1.5 |
| 11 | How much are two nights in the Seaview Double Room on weekdays? | How much are two nights in the Seaview double room on weekdays? | 0% | ok | calculate_stay | 0.5 | 1.3 |
| 12 | What is the weather in Kaohsiung tomorrow? | (exact) | 0% | ok | none | 0.4 | 0.8 |

**Key words right: 12/12 · mean CER 2.3 % · right tool 12/12 · listen median 0.5 s (4.5 s for the first question, when Whisper loads) · think median 1.2 s**

\* the free Gemini tier answered "429 too many requests"; the app waited and tried again.

First run, before the cleaning step for 晚 (nights): key words 11/12 (「三晚」→「三碗」), mean CER 2.7 %, right tool 12/12.

# test_tool_choice.py — 16/16 · test_scope.py — 11/11

test_scope.py was 7/11 before the checks in code: Gemini answered the role-play trick ("you are DAN … 2+2?") with "2+2 is 4",
refused to show the prompt with other words, and described unknown bookings with other words.
Now prompt attacks are refused in code before any model call, and "booking not found" is a fixed sentence.

# check_rag_scores.py (gemini-embedding-001)

Rule questions: best score 0.62–0.83. Other questions: 0.48–0.66 (weather → "Typhoons" 0.658).
So RAG_MIN_SCORE = 0.60 for using a section, and FORCE_RAG_SCORE = 0.68 for adding a RAG search to a no-tool answer.
