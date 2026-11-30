"""Download NFS-2023-TE (5 daily zip files, ~188 MB) from the FlowFrontiers GitHub repository
and convert each day to Parquet (much faster to load than CSV).

Usage:  python scripts/download_data.py   ->  data/raw/{Monday..Friday}.parquet
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/FlowFrontiers/CyberML-DataQuality/main/4-NFS-2023/NFS-2023-TE/datasets"
OUT = Path("data/raw")

OUT.mkdir(parents=True, exist_ok=True)
for day in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]:
    target = OUT / f"{day}.parquet"
    if target.exists():
        print(f"{day}: already downloaded")
        continue
    print(f"{day}: downloading…", flush=True)
    with urllib.request.urlopen(f"{BASE}/{day}.csv.zip") as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    with z.open(f"{day}.csv") as f:
        pd.read_csv(f, low_memory=False).to_parquet(target, index=False)
    print(f"{day}: saved {target}")
