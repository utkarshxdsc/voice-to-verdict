# Voice-to-Verdict

Do AI interview-practice tools judge what you say, or how you say it?

I recorded the same answers twice (fluent, and disfluent with "um/uh", long pauses and a flat voice) and measured how much human scores and an LLM judge's scores moved when only the delivery changed.

## Design
- 6 questions (Formula 1 and movies), each with a strong and a weak script (12 scripts), each read fluently and disfluently by me: 24 clips. The words are identical within a script, so only delivery differs.
- **Delivery** measured with librosa: pause ratio, long pauses, speaking rate (wpm), pitch variation, loudness variation.
- **Speech to text:** faster-whisper, TODO model size, run twice: default, and with a filler-style prompt to try to keep "um/uh".
- **LLM judge:** TODO model name, scores the Whisper transcript on structure, specificity and relevance (1-5), averaged over 3 runs.
- **Human raters:** TODO 2 people (who, e.g. classmates), blind to the condition, same rubric, content only. Each rated all 24 clips in a shuffled order.
- **Statistic:** for each script, fluent minus disfluent. Mean, 95% bootstrap CI over scripts, Wilcoxon signed-rank test (n = 12 scripts).

## Results (fluent minus disfluent, same words)

| Measure | Difference | 95% CI | p |
|---|---|---|---|
| LLM total score | +0.22 | [-0.08, 0.53] | 0.227 |
| Human total score | -0.75 | [-1.58, 0.00] | 0.098 |
| Pause ratio | -0.09 | [-0.12, -0.06] | 0.001 |
| Long pauses per clip | -1.67 | [-2.25, -1.08] | 0.002 |
| Speaking rate (wpm) | +56.4 | [47.3, 66.4] | <0.001 |
| Fillers kept by Whisper, default | -0.08 | [-0.25, 0.00] | 1.000 |
| Fillers kept by Whisper, prompted | -3.58 | [-4.83, -2.33] | 0.002 |

Scores are the sum of three 1-5 ratings (3 to 15).

1. **The delivery manipulation worked.** Disfluent clips had more pauses and were about 56 words per minute slower.
2. **Whisper hides the disfluency by default.** It kept 0.1 "um/uh" per disfluent clip. With a filler-style prompt it kept 3.6.
3. **The LLM judge showed no detectable delivery effect** (+0.22, CI includes 0). It reads only words, so it cannot see how they were said. It separated content well: strong scripts 14.4 vs weak 7.0.
4. **The human ratings did not separate strong from weak content** (12.1 vs 12.0), so the human delivery result (-0.75, p = 0.098; disfluent clips scored slightly *higher*) is **not interpretable**. Agreement between raters was moderate for structure and specificity (weighted kappa 0.44, 0.47) and low for relevance (0.12). Human vs LLM Spearman was 0.03. I treat the human side as a failed pilot, not a finding.

![Delivery effect](results/delivery_effect.png)

## What this means
A coach that scores only the transcript is blind to delivery twice over: the LLM reads only words, and the default transcription removes the "ums" a listener hears. This result does not say humans are biased by delivery (my human data could not show that). It does suggest that delivery should be measured from the audio (pause ratio, pace), which worked cleanly here, and reported separately from content scores.

## Limitations
- Small: 12 scripts, one speaker, acted (not natural) delivery.
- Nine comparisons were run with no multiple-comparison correction. Only the delivery measures and the Whisper filler result are far from the threshold.
- Human raters used a narrow range (totals 9-15 of 3-15), so the human comparison is inconclusive. A larger, better-briefed rater pool is needed.
- The LLM judge and Whisper settings are one configuration each.
- Scripts are invented test material, not my real experiences.

## Run it
```
pip install -r requirements.txt
python src/analyze.py
```
Recordings and rating sheets are not in the repo.

## AI tools and what I checked by hand
TODO: say which AI tools you used for the code and scripts. List what you checked yourself (for example: listened to clips against the key, read transcripts, confirmed the numbers in `results/summary.txt`).
