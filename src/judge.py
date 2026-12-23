import json, re, time
import pandas as pd
from google import genai

MODEL = "gemini-3.5-flash-lite"   # from list_models.py
RUNS = 3
client = genai.Client()                   # reads GEMINI_API_KEY

QUESTIONS = {

    "Q01": "What's the greatest Formula 1 race ever, and why?",
    "Q02": "What's the best movie ending, and why?",
    "Q03": "Explain how tyre strategy works in Formula 1.",
    "Q04": "Explain time dilation in Interstellar.",
    "Q05": "Who is the greatest Formula 1 driver, and why?",
    "Q06": "Who is the best movie villain, and why?",
}
RUBRIC = """Score the CONTENT of this spoken answer using only the transcript. Ignore filler words, pacing and style.
Give integer scores from 1 to 5:
- structure: 1 = rambling, no clear point; 3 = a point with some reasons; 5 = clear point, reasons in order, closing line
- specificity: 1 = vague and generic; 3 = some concrete details; 5 = many concrete names, facts or examples
- relevance: 1 = does not answer the question; 3 = partly; 5 = answers it directly throughout
Return ONLY JSON: {"structure": n, "specificity": n, "relevance": n}"""

def ask(prompt):
    for attempt in range(3):
        try:
            return client.models.generate_content(model=MODEL, contents=prompt).text
        except Exception as e:
            print("retrying after error:", str(e)[:120])
            time.sleep(20)
    return ""

feat = pd.read_csv("results/features.csv")
rows = []
for _, r in feat.iterrows():
    prompt = f"{RUBRIC}\n\nQuestion: {QUESTIONS[r.question]}\n\nTranscript: {r.transcript_default}"
    for run in range(RUNS):
        m = re.search(r"\{.*?\}", ask(prompt), re.S)
        try:
            rows.append(dict(clip=r["clip"], run=run, **json.loads(m.group())))
        except Exception:
            print("parse failed:", r["clip"], run)
        time.sleep(4)
    print("scored", r["clip"])
pd.DataFrame(rows).to_csv("results/llm_scores.csv", index=False)
print("saved results/llm_scores.csv")