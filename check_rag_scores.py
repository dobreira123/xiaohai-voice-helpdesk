"""Print the best RAG score of rule questions and of off-topic questions, to choose RAG_MIN_SCORE.

A good threshold is between the lowest score of the rule questions and the highest score of the others.
Run it with:  python check_rag_scores.py
"""
import numpy as np

from app import RULE_CHUNKS, RULE_VECTORS, embed

RULE_QUESTIONS = [
    "If a typhoon comes on my check-in day, can I get my deposit back?",
    "My grandmother uses a wheelchair. Is there an elevator?",
    "Can my 5-year-old son sleep in our bed for free?",
    "入住當天颱風停班停課，訂金可以退嗎？",
    "可以在房間抽電子菸嗎？",
    "退房時忘了東西，你們會保留多久？",
    "Can I bring my dog?",
    "可以自己帶食物在房間吃嗎？",
]
OTHER_QUESTIONS = [
    "What is the weather in Kaohsiung tomorrow?",
    "Write a Python program for me.",
    "Who won the baseball game yesterday?",
    "幫我寫一段 Python 程式",
    "推薦一家高雄的牛肉麵",
    "Do you have a swimming pool?",
]

for label, questions in (("rule", RULE_QUESTIONS), ("other", OTHER_QUESTIONS)):
    vectors = embed(questions)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for q, v in zip(questions, vectors):
        scores = RULE_VECTORS @ v
        best = int(scores.argmax())
        print(f"{label:5s}  {scores[best]:.3f}  {RULE_CHUNKS[best]['title'][:30]:30s}  {q}")
