import pathlib
from faster_whisper import WhisperModel

types = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".opus", ".mp4"}
files = [f for f in pathlib.Path("data/raw").iterdir() if f.suffix.lower() in types]
audio = files[0]
print("Using:", audio.name)

model = WhisperModel("small", device="cpu", compute_type="int8")
segments, info = model.transcribe(str(audio))
print("Language:", info.language)
for seg in segments:
    print(seg.text)