r"""Web app: record an answer in the browser, get transcript, content scores, delivery numbers and a spectrogram.
Run:  python app\main.py   then open http://127.0.0.1:8000"""
import base64
import io
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import core

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse

app = FastAPI(title="Voice-to-Verdict")
HERE = Path(__file__).resolve().parent


def spectrogram_png(wav):
    import librosa
    import numpy as np
    y, sr = librosa.load(str(wav), sr=16000)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64), ref=np.max)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma", extent=[0, len(y) / sr, 0, sr / 2000])
    ax.set_xlabel("seconds")
    ax.set_ylabel("kHz")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def home():
    return FileResponse(HERE / "index.html")


@app.get("/api/questions")
def questions():
    return [{"id": q["id"], "question": q["question"]} for q in core.load_scripts()]


@app.post("/api/analyze")
def analyze(question_id: int = Form(...), audio: UploadFile = File(...)):
    suffix = Path(audio.filename or "clip.webm").suffix or ".webm"
    with tempfile.TemporaryDirectory() as tmp:
        src, wav = Path(tmp) / ("in" + suffix), Path(tmp) / "clip.wav"
        src.write_bytes(audio.file.read())
        core.to_wav(src, wav)
        transcript = core.transcribe(wav)
        words = len(transcript.split())
        result = {
            "transcript": transcript,
            "fillers_in_transcript": core.count_fillers(transcript),
            "delivery": core.delivery_features(wav, words),
            "spectrogram": spectrogram_png(wav),
            "scores": None,
            "score_error": None,
        }
        try:
            result["scores"] = core.llm_score(core.question_text(question_id), transcript)
        except core.LLMError as err:
            result["score_error"] = str(err)
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
