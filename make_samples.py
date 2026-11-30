"""Build small sample CSVs for the web demo from the *held-out* flows of train_deploy.py
(the deployment model never saw them). Keeps the original NFStream columns, including IPs.

Usage:  python make_samples.py   ->  web/samples/*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent / "src"))
from nids.data import DAYS, LABEL, feature_columns  # noqa: E402

OUT = Path("web/samples")
SAMPLES = {  # file name: (day, max benign flows, max flows per attack class)
    "wednesday_dos.csv": ("Wednesday", 1200, 150),
    "thursday_portscan_web.csv": ("Thursday", 1200, 300),
    "friday_ddos_bot.csv": ("Friday", 1200, 200),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Rebuild exactly the same de-duplicated table and split as train_deploy.py, but keep all raw columns.
    frames = []
    for d in DAYS:
        raw = pd.read_parquet(f"data/raw/{d}.parquet")
        key = feature_columns(raw.columns) + [LABEL]
        frames.append(raw.drop_duplicates(subset=key).assign(day=d))
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=key, ignore_index=True)
    _, test_idx = train_test_split(np.arange(len(df)), test_size=0.2, stratify=df[LABEL], random_state=42)
    test = df.iloc[test_idx]

    rng = np.random.default_rng(0)
    for name, (day, n_benign, n_attack) in SAMPLES.items():
        part = test[test.day == day]
        picks = []
        for label, grp in part.groupby(LABEL):
            n = n_benign if label == "BENIGN" else n_attack
            picks.append(grp.sample(min(n, len(grp)), random_state=0))
        sample = pd.concat(picks).sample(frac=1, random_state=int(rng.integers(1e6))).drop(columns="day")
        sample.to_csv(OUT / name, index=False)
        print(name, len(sample), sample[LABEL].value_counts().to_dict())


if __name__ == "__main__":
    main()
