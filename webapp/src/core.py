"""Shared code for Voice-to-Verdict: paths, clip names, text cleaning,
Whisper transcription, delivery measurements and the LLM judge."""
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
AUDIO = DATA / "audio"
RESULTS = ROOT / "results"
SCRIPTS_FILE = DATA / "scripts" / "scripts.json"
KEY_FILE = DATA / "key.csv"

AUDIO_TYPES = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".opus", ".mp4", ".webm", ".3gp", ".amr"}
DIMENSIONS = ["structure", "specificity", "relevance"]
CLIP_RE = re.compile(r"^Q(\d{2})_([SW])([FD])$", re.I)

# The same rubric is given to the human raters and to the LLM judge.
RUBRIC = """Score the CONTENT of the answer only. Ignore pace, pauses, filler words ("um", "uh") and tone of voice.
- structure: 1 = rambling, no clear point; 3 = a point with some support; 5 = a clear claim, reasons in a logical order, and a conclusion.
- specificity: 1 = only generic statements; 3 = some concrete details; 5 = concrete names, numbers, events or examples throughout.
- relevance: 1 = does not answer the question; 3 = partly answers it; 5 = answers it directly throughout.
Use whole numbers from 1 to 5."""


# ---------- small helpers ----------
def load_env():
    """Read KEY=value lines from .env into os.environ (no extra package needed)."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value and not os.environ.get(name.strip()):
            os.environ[name.strip()] = value


def load_scripts():
    return json.loads(SCRIPTS_FILE.read_text(encoding="utf-8"))


def script_text(question_id, content):
    for q in load_scripts():
        if int(q["id"]) == int(question_id):
            return q["strong" if content.upper() == "S" else "weak"]
    raise KeyError(question_id)


def question_text(question_id):
    for q in load_scripts():
        if int(q["id"]) == int(question_id):
            return q["question"]
    raise KeyError(question_id)


def parse_clip(name):
    """'Q03_WD' -> (3, 'W', 'D'), or None if the name does not fit."""
    m = CLIP_RE.match(name)
    if not m:
        return None
    return int(m.group(1)), m.group(2).upper(), m.group(3).upper()


def ffmpeg_exe():
    """Use ffmpeg from PATH if it runs, otherwise the copy that comes with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        try:
            subprocess.run([found, "-version"], capture_output=True, check=True)
            return found
        except Exception:
            pass
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as err:
        raise SystemExit("No working ffmpeg. Run: pip install imageio-ffmpeg") from err


def to_wav(src, dst):
    """Convert any audio file to 16 kHz mono wav."""
    result = subprocess.run(
        [ffmpeg_exe(), "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)],
        capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg failed on %s:\n%s" % (Path(src).name, result.stderr[-600:]))


# ---------- text cleaning, word error rate, fillers ----------
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + number_words(n % 100))
    if n < 1000000:
        return number_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + number_words(n % 1000))
    return str(n)


FILLER_RE = re.compile(r"\b(?:u+m+|u+h+|e+r+m+|e+r+|h+m+|m+h?m+)\b", re.I)


def count_fillers(text):
    return len(FILLER_RE.findall(text))


def strip_fillers(text):
    return FILLER_RE.sub(" ", text)


def normalize(text):
    """Lower-case, spell out numbers, drop punctuation, so 'forty percent' matches '40%'."""
    text = text.lower().replace("%", " percent ").replace("-", " ").replace("\u2019", "'")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"\d+", lambda m: " " + number_words(int(m.group())) + " ", text)
    text = re.sub(r"[^a-z' ]", " ", text)
    return " ".join(text.split())


def word_error_rate(reference, hypothesis):
    import jiwer
    ref, hyp = normalize(reference), normalize(strip_fillers(hypothesis))
    if not ref:
        return float("nan")
    return float(jiwer.wer(ref, hyp)) if hyp else 1.0


def disfluent_plan(text):
    """Same rule as the guide page: where the um/uh and the long pauses go."""
    words = text.split(" ")
    ends = [i for i, w in enumerate(words) if re.search(r"[.!?:]$", w) and i < len(words) - 1]
    if not ends:
        return [], []
    nearest = lambda target: min(ends, key=lambda i: (abs(i - target), i))
    pauses = {nearest(len(words) / 3), nearest(2 * len(words) / 3)}
    fillers = [i for i in range(len(words)) if i not in pauses and i % 9 == 4 and i < len(words) - 2]
    return fillers, sorted(pauses)


def expected_fillers(text, delivery):
    return len(disfluent_plan(text)[0]) if delivery.upper() == "D" else 0


# ---------- Whisper ----------
_model = {}
# A prompt full of fillers nudges Whisper to keep "um" and "uh" instead of tidying them away.
FILLER_PROMPT = "Umm, so, uh, let me think. Well, um, I mean, uh, it was, you know, like, hmm, okay."


def transcribe(path, model_size="small"):
    from faster_whisper import WhisperModel
    if model_size not in _model:
        _model[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _info = _model[model_size].transcribe(
        str(path), language="en", beam_size=5, vad_filter=False,
        condition_on_previous_text=False, initial_prompt=FILLER_PROMPT)
    return " ".join(seg.text.strip() for seg in segments).strip()


# ---------- delivery measurements (librosa) ----------
def delivery_features(path, word_count=None):
    import librosa
    import numpy as np
    sr, hop = 16000, 256
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    duration = len(y) / sr
    out = {"duration_s": round(duration, 2)}
    intervals = librosa.effects.split(y, top_db=35, frame_length=1024, hop_length=hop)
    if len(intervals) == 0:
        return out
    gaps = [(intervals[i + 1][0] - intervals[i][1]) / sr for i in range(len(intervals) - 1)]
    pauses = [g for g in gaps if g >= 0.3]
    span = (intervals[-1][1] - intervals[0][0]) / sr
    out.update({
        "speech_span_s": round(float(span), 2),
        "pause_count": len(pauses),
        "long_pauses": int(sum(g >= 1.5 for g in pauses)),
        "longest_pause_s": round(float(max(pauses)), 2) if pauses else 0.0,
        "pause_ratio": round(float(sum(pauses) / span), 3) if span else 0.0,
    })
    if word_count:
        out["speaking_rate_wpm"] = round(float(word_count / span * 60), 1) if span else None
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=500, sr=sr, frame_length=2048, hop_length=hop * 2)
    f0 = f0[~np.isnan(f0)]
    if len(f0) > 10:
        out["pitch_mean_hz"] = round(float(np.mean(f0)), 1)
        out["pitch_std_semitones"] = round(float(np.std(12 * np.log2(f0 / np.median(f0)))), 2)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-6)
    mask = np.zeros(len(rms), dtype=bool)
    for s, e in intervals:
        mask[s // hop: e // hop + 1] = True
    if mask.sum() > 10:
        out["energy_mean_db"] = round(float(db[mask].mean()), 1)
        out["energy_std_db"] = round(float(db[mask].std()), 2)
    return out


# ---------- LLM judge ----------
class LLMError(Exception):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind  # "key", "model", "rate", "other"


def llm_settings():
    load_env()
    key = os.environ.get("LLM_API_KEY", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip() or "gemini-2.5-flash"
    base = os.environ.get("LLM_BASE_URL", "").strip() or "https://generativelanguage.googleapis.com/v1beta"
    return key, model, base


def llm_score(question, transcript):
    """Ask the judge for 1-5 scores. Returns {'structure':n,'specificity':n,'relevance':n}."""
    key, model, base = llm_settings()
    if not key:
        raise LLMError("key", "No LLM_API_KEY found. Put it in the .env file (see step 9).")
    prompt = ("You are grading a spoken answer from its transcript.\n\n%s\n\nQuestion: %s\n\n"
              "Transcript:\n\"\"\"\n%s\n\"\"\"\n\n"
              'Reply with JSON only: {"structure": n, "specificity": n, "relevance": n}'
              % (RUBRIC, question, transcript))
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.7,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {d: {"type": "INTEGER"} for d in DIMENSIONS},
                "required": DIMENSIONS,
            },
        },
    }
    request = urllib.request.Request(
        "%s/models/%s:generateContent" % (base.rstrip("/"), model),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=90) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")[:300]
            if err.code in (400, 401, 403) and ("API key" in detail or "API_KEY" in detail or err.code in (401, 403)):
                raise LLMError("key", "The API key was rejected (%s). %s" % (err.code, detail))
            if err.code == 404:
                raise LLMError("model", "Model '%s' not found. Change LLM_MODEL in .env. %s" % (model, detail))
            if err.code == 429 or err.code >= 500:
                if attempt < 3:
                    time.sleep(20 * (attempt + 1))
                    continue
                raise LLMError("rate", "Rate limit or server busy (%s). Try again later." % err.code)
            raise LLMError("other", "HTTP %s: %s" % (err.code, detail))
        except urllib.error.URLError as err:
            raise LLMError("other", "Could not reach the API: %s" % err.reason)
    try:
        text = payload["candidates"][0]["content"]["parts"][0]["text"]
        match = re.search(r"\{.*\}", text, re.S)
        data = json.loads(match.group(0))
        return {d: max(1, min(5, int(round(float(data[d]))))) for d in DIMENSIONS}
    except Exception:
        raise LLMError("other", "Could not read the model's answer: %s" % json.dumps(payload)[:300])
