"""Download NASA MDP datasets (pc1, pc3) from OpenML and store them unchanged.

Usage:
    python src/download_data.py

Raw files are written ONCE to data/raw/ and must never be edited afterwards.
All cleaning happens in notebooks/01_eda.ipynb -> data/processed/.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from sklearn.datasets import fetch_openml

RANDOM_STATE = 42  # fixed for the whole project (no randomness used here)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

DATASETS = {
    "pc1": 1068,  # NASA MDP pc1, 1109 modules, 21 metrics + defects
    "pc3": 1050,  # NASA MDP pc3, 1563 modules, 37 metrics + c
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, data_id in DATASETS.items():
        out = RAW_DIR / f"{name}_raw.csv"
        if out.exists() and not force:
            print(f"[skip] {out.name} already exists (raw data are immutable)")
        else:
            bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
            df = bunch.frame
            df.to_csv(out, index=False)
            print(f"[ok]   {name}: id={data_id}, shape={df.shape}, target={bunch.target_names}")
        manifest[name] = {
            "openml_data_id": data_id,
            "file": out.name,
            "sha256": sha256(out),
            "url": f"https://www.openml.org/d/{data_id}",
        }
    manifest["downloaded_at_utc"] = datetime.now(timezone.utc).isoformat()
    (RAW_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"[ok]   manifest -> {RAW_DIR / 'MANIFEST.json'}")


if __name__ == "__main__":
    import sys

    main(force="--force" in sys.argv)
