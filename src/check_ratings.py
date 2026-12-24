import pandas as pd
dims = ["structure", "specificity", "relevance"]
key = pd.read_csv("data/key.csv")[["clip_id", "clip"]]
feat = pd.read_csv("results/features.csv")[["clip", "content", "delivery"]]
for n in "AB":
    r = pd.read_csv(f"rating/rater_{n}_done.csv").merge(key, on="clip_id").merge(feat, on="clip")
    r["total"] = r[dims].sum(axis=1)
    print("Rater", n, "| rows:", len(r), "| unique clips:", r.clip_id.nunique())
    print(" by content:", r.groupby("content")["total"].mean().round(2).to_dict())
    print(" by delivery:", r.groupby("delivery")["total"].mean().round(2).to_dict())
    print(" totals spread:", r["total"].value_counts().sort_index().to_dict())