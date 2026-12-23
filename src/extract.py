import pathlib, re, subprocess
import numpy as np, pandas as pd, librosa, imageio_ffmpeg
from faster_whisper import WhisperModel

RAW, AUDIO, OUT = pathlib.Path("data/raw"), pathlib.Path("data/audio"), pathlib.Path("results")
AUDIO.mkdir(parents=True, exist_ok=True); OUT.mkdir(exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FILLERS = {"um", "uh", "umm", "uhh", "er", "erm", "ah", "hmm", "mm"}
PROMPTED = True   # set False to skip the second transcription and save ~15 min
PROMPT = "Umm, let me think, uh, like, hmm... okay, so, um, yeah."

for f in sorted(RAW.glob("Q*.*")):
    wav = AUDIO / (f.stem + ".wav")
    if not wav.exists():
        subprocess.run([FFMPEG, "-y", "-i", str(f), "-ac", "1", "-ar", "16000", str(wav)],
                       check=True, capture_output=True)

model = WhisperModel("small", device="cpu", compute_type="int8")

def transcribe(wav, prompt=None):
    segs, _ = model.transcribe(str(wav), word_timestamps=True, language="en", initial_prompt=prompt)
    return [(w.word.strip(), w.start, w.end) for s in segs for w in (s.words or [])]

def count_fillers(words):
    return sum(re.sub(r"[^a-z]", "", w[0].lower()) in FILLERS for w in words)

def audio_feats(wav):
    y, sr = librosa.load(str(wav), sr=16000)
    dur = len(y) / sr
    iv = librosa.effects.split(y, top_db=30)
    voiced = sum(e - s for s, e in iv) / sr
    gaps = [(iv[i + 1][0] - iv[i][1]) / sr for i in range(len(iv) - 1)]
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    f0 = librosa.yin(y, fmin=70, fmax=350, sr=sr, frame_length=2048, hop_length=512)
    n = min(len(rms), len(f0))
    mask = rms[:n] > 0.1 * rms.max()
    f0v = f0[:n][mask]
    st = np.clip(12 * np.log2(f0v / np.median(f0v)), -12, 12)
    return dict(duration_s=round(dur, 2), pause_ratio=round(1 - voiced / dur, 3),
                long_pauses=sum(g >= 0.7 for g in gaps), longest_pause_s=round(max(gaps, default=0), 2),
                pitch_std_st=round(float(st.std()), 2),
                rms_cv=round(float(rms[:n][mask].std() / rms[:n][mask].mean()), 3))

rows = []
for wav in sorted(AUDIO.glob("Q*.wav")):
    name = wav.stem
    w = transcribe(wav)
    wp = transcribe(wav, PROMPT) if PROMPTED else []
    span = (w[-1][2] - w[0][1]) if w else 1
    row = dict(clip=name, question=name[:3], content=name[4], delivery=name[5],
               n_words=len(w), wpm=round(len(w) / span * 60, 1),
               filler_count_default=count_fillers(w),
               filler_count_prompted=count_fillers(wp) if PROMPTED else np.nan,
               transcript_default=" ".join(x[0] for x in w),
               transcript_prompted=" ".join(x[0] for x in wp))
    row.update(audio_feats(wav))
    rows.append(row)
    print("done", name)

pd.DataFrame(rows).to_csv(OUT / "features.csv", index=False)
print("saved results/features.csv")