"""Load and clean the NFS-2023-TE dataset (one file per weekday).

Cleaning is deliberately model-free (no statistics are learned here), so it can be
applied to the whole dataset without leaking information into the evaluation:
  1. drop identifier / timestamp columns that would let a model memorise hosts or time,
  2. drop columns that are constant in the whole dataset,
  3. remove exact duplicate flows (about half of each day), so the same flow can never
     be in both the training and the test fold.
"""
from pathlib import Path

import pandas as pd

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
ATTACK_DAYS = DAYS[1:]  # Monday has no attacks

# Identifiers and absolute timestamps: they describe *which* hosts talked and *when*,
# not *how* the traffic behaves, so a model using them would not generalise.
ID_COLUMNS = [
    "id", "expiration_id", "src_ip", "src_mac", "src_oui", "dst_ip", "dst_mac", "dst_oui",
    "src_port",  # ephemeral client port: random per connection
    "ip_version", "vlan_id",
    "bidirectional_first_seen_ms", "bidirectional_last_seen_ms",
    "src2dst_first_seen_ms", "src2dst_last_seen_ms",
    "dst2src_first_seen_ms", "dst2src_last_seen_ms",
]
# Always zero in NFS-2023-TE.
CONSTANT_COLUMNS = ["bidirectional_urg_packets", "src2dst_urg_packets", "dst2src_urg_packets"]
LABEL = "label"
BENIGN = "BENIGN"


def feature_columns(columns):
    """Model inputs: everything except identifiers, constant columns and the label."""
    drop = set(ID_COLUMNS) | set(CONSTANT_COLUMNS) | {LABEL}
    return [c for c in columns if c not in drop]


def load_day(day, data_dir="data/raw", deduplicate=True):
    """One day as a DataFrame of model features + label (cleaned, optionally de-duplicated)."""
    path = Path(data_dir) / f"{day}.parquet"
    if not path.exists():
        path = Path(data_dir) / f"{day}.csv"
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, low_memory=False)
    df = df[feature_columns(df.columns) + [LABEL]]
    if deduplicate:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def split_xy(df, task="multiclass"):
    """X (features) and y. Binary: 0 = benign, 1 = attack. Multi-class: the label string."""
    X = df.drop(columns=[LABEL])
    y = (df[LABEL] != BENIGN).astype(int) if task == "binary" else df[LABEL]
    return X, y
