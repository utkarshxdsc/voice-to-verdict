import pathlib, random, shutil
import pandas as pd

raw = pathlib.Path("data/raw")
clips = sorted(p.stem for p in raw.glob("Q0*.mp3"))
ids = list(range(1, len(clips) + 1)); random.Random(42).shuffle(ids)
key = pd.DataFrame({"clip": clips, "clip_id": [f"clip_{i:02d}" for i in ids]})
key.to_csv("data/key.csv", index=False)          # PRIVATE, never share this

out = pathlib.Path("rating/clips"); out.mkdir(parents=True, exist_ok=True)
for _, r in key.iterrows():
    shutil.copy(raw / f"{r['clip']}.mp3", out / f"{r['clip_id']}.mp3")
    
for name, seed in [("A", 1), ("B", 2)]:
    order = key.clip_id.tolist(); random.Random(seed).shuffle(order)
    pd.DataFrame({"clip_id": order, "structure": "", "specificity": "", "relevance": ""}
                 ).to_csv(f"rating/rater_{name}.csv", index=False)
print("done:", len(clips), "clips")