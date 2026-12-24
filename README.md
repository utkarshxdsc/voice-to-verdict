<div align="center">

# 🎙️ Voice-to-Verdict

### Do AI interview coaches judge *what* you say, or *how* you say it?

A controlled experiment on speech-to-text and LLM scoring, plus a small web app that runs the same ideas live.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Whisper](https://img.shields.io/badge/faster--whisper-speech--to--text-1b6a85)
![librosa](https://img.shields.io/badge/librosa-audio%20features-b4530f)
![Gemini](https://img.shields.io/badge/Gemini-LLM%20judge-4285F4?logo=googlegemini&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-web%20app-009688?logo=fastapi&logoColor=white)

</div>

---

## TL;DR

I read the **same answers twice**, once fluent and once disfluent (um/uh, long pauses, flat voice), and measured how far scores moved when **only the delivery changed**.

| Finding | Evidence |
|---|---|
| 🎯 **My two reading styles really differed** | Pause ratio −0.09, long pauses −1.67, speaking rate +56 wpm (fluent minus disfluent, all p ≤ 0.002) |
| 🙈 **Whisper hides disfluency by default** | It kept **0.1** "um/uh" per disfluent clip. A filler-style prompt raised that to **3.6** (p = 0.002) |
| 🤖 **The LLM judge showed no detectable delivery effect** | +0.22 points, 95% CI [−0.08, 0.53], p = 0.23. It only sees the words, and it separated strong from weak content clearly (14.4 vs 7.0) |
| 👥 **Human ratings: inconclusive** | Raters did not separate strong from weak content (12.1 vs 12.0), so the human delivery result is not interpretable. I report it as a failed pilot |

> **Takeaway:** a coach that scores only the transcript is blind to delivery twice over. The LLM reads only words, and default transcription deletes the "ums" a listener would hear. Delivery can be measured cleanly from the audio itself, so it should be reported separately from content.

---

## How it works

```mermaid
flowchart LR
    A[12 scripts<br/>6 questions x strong/weak] --> B[Record each script<br/>fluent + disfluent<br/>24 clips]
    B --> C[faster-whisper<br/>default vs filler prompt]
    B --> D[librosa<br/>pauses, pace, pitch, loudness]
    B --> E[2 human raters<br/>blind, content only]
    C --> F[LLM judge<br/>structure / specificity / relevance]
    D --> G[Paired comparison<br/>fluent minus disfluent]
    E --> G
    F --> G
    G --> H[Bootstrap CI + Wilcoxon]
```

**Design.** 6 questions on Formula 1 and movies. Each has a *strong* script (specific, ordered, with evidence) and a *weak* one (vague, generic). Every script is read fluently and disfluently, so the words are identical and only delivery differs: **2 × 2 × 6 = 24 clips**, one speaker.

**Measures.**
- **Delivery (librosa):** pause ratio, long pauses (1.5 s+), speaking rate, pitch variation, loudness variation.
- **Speech-to-text:** faster-whisper `small`, run twice: default, and with a filler-style prompt to try to keep "um/uh".
- **LLM judge:** `gemini-3.5-flash-lite` scores each transcript 1 to 5 on structure, specificity and relevance, averaged over 3 runs.
- **Humans:** two raters, blind to condition, same rubric, content only, each rating all 24 clips in a shuffled order.

**Statistics.** For each script: fluent minus disfluent. Mean, 95% bootstrap CI over scripts (10,000 resamples), Wilcoxon signed-rank test (n = 12 scripts).

---

## Results

Fluent minus disfluent, same words. Scores are the sum of three 1–5 ratings (3 to 15).

| Measure | Difference | 95% CI | p |
|---|---:|---|---:|
| LLM total score | +0.22 | [−0.08, 0.53] | 0.227 |
| Human total score | −0.75 | [−1.58, 0.00] | 0.098 |
| Pause ratio | −0.09 | [−0.12, −0.06] | 0.001 |
| Long pauses per clip | −1.67 | [−2.25, −1.08] | 0.002 |
| Speaking rate (wpm) | +56.4 | [47.3, 66.4] | < 0.001 |
| Whisper fillers kept, default | −0.08 | [−0.25, 0.00] | 1.000 |
| Whisper fillers kept, prompted | −3.58 | [−4.83, −2.33] | 0.002 |

![Delivery effect](results/delivery_effect.png)

**Validity check (strong vs weak content).** LLM: 14.4 vs 7.0. Human raters: 12.1 vs 12.0. The LLM tracks content; the human pilot did not, which is why I do not interpret the human delivery effect. Rater agreement (weighted kappa): structure 0.44, specificity 0.47, relevance 0.12. Human vs LLM Spearman: 0.03.

---

## Web app demo

Record an answer in the browser and get the transcript (fillers highlighted), content scores, delivery measures and a spectrogram.

**60-second demo:** two answers to the same question, one fluent and one with "um/uh" and long pauses. The delivery numbers change clearly while the content score barely moves, because the scorer only reads the words.

<!-- DEMO VIDEO: paste the uploaded video link on its own line below this comment, then delete this comment. -->

<p align="center">
  <img src="results/webapp1.png" width="46%" alt="Transcript and content scores">
  <img src="results/webapp2.png" width="46%" alt="Delivery measures and spectrogram">
</p>

It runs locally and is not hosted, because the speech model is too heavy for free hosting tiers. The app is a separate wrapper around the same ideas (Whisper, librosa, an LLM judge), not part of the experiment's analysis.

```bash
pip install fastapi uvicorn python-multipart imageio-ffmpeg
cp webapp/.env.example webapp/.env     # add your Gemini key and model name
python webapp/app/main.py              # open http://127.0.0.1:8000
```

---

## Limitations (read these before trusting any number)

- **Small and acted.** 12 scripts, one speaker, scripted disfluency. Real hesitations may differ.
- **Human side inconclusive.** Raters used a narrow range (totals 9–15 of a possible 3–15) and did not separate strong from weak content. A larger, better-briefed pool is needed.
- **Nine comparisons, no multiple-comparison correction.** The delivery-measure and Whisper-filler results are far from the threshold; the human and LLM score results are not.
- **One configuration each** for Whisper and the LLM judge. The LLM sees only the transcript, never the audio.
- **Invented test scripts.** They are not my real experiences.

---

## Repo layout

```
src/            pipeline: features, transcription, LLM scoring, analysis
results/        summary.txt and charts
webapp/         FastAPI + single-page recorder
docs/           screenshots
```

Recordings and rating sheets stay off GitHub (`.gitignore`). API keys live in `.env`, which is also ignored.

---

## AI tools and what I checked by hand

I used Claude to help plan the study, write and debug code, and draft the scripts and this README. I recorded all audio myself, ran every step on my own machine, listened to clips against the answer key to confirm the labels, read transcripts next to the scripts, and checked the numbers above against `results/summary.txt`.

<!-- Edit the sentence above so it states exactly what is true for you. -->
