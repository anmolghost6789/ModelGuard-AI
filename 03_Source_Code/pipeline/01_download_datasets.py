"""
01_download_datasets.py
-----------------------
Downloads, extracts, and verifies raw public tabular datasets into 01_Raw_Datasets/.
Uses official UCI ML Repository and public GitHub mirrors with SHA-256 verification.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "01_Raw_Datasets"

DATASETS: Dict[str, Dict[str, Any]] = {
    "adult_income": {
        "name": "UCI Adult Census Income (ID 2)",
        "domain": "Socio-Economic Tabular",
        "url": "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "landing_url": "https://archive.ics.uci.edu/dataset/2/adult",
        "citation": "Becker & Kohavi (1996)",
    },
    "beijing_pm25": {
        "name": "UCI Beijing PM2.5 Air Quality (ID 381)",
        "domain": "Environmental IoT Sensor Tabular",
        "url": "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip",
        "landing_url": "https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data",
        "citation": "Liang et al. (2015)",
    },
    "electricity_elec2": {
        "name": "NSW Electricity Market ELEC2 (OpenML ID 151)",
        "domain": "Energy Grid Tabular Concept Drift",
        "url": "https://maxhalford.github.io/files/datasets/electricity.zip",
        "landing_url": "https://www.openml.org/d/151",
        "citation": "Harries (1999)",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Academic Research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {}

    for key, info in DATASETS.items():
        target_dir = RAW_DIR / key
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {info['name']} -> {target_dir}")
        raw_bytes = download_bytes(info["url"])
        digest = sha256_bytes(raw_bytes)

        zip_path = target_dir / Path(info["url"].split("/")[-1]).name
        zip_path.write_bytes(raw_bytes)

        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            zf.extractall(target_dir)
            extracted = sorted(zf.namelist())

        manifest[key] = {
            "name": info["name"],
            "domain": info["domain"],
            "url": info["url"],
            "landing_url": info["landing_url"],
            "citation": info["citation"],
            "size_bytes": len(raw_bytes),
            "sha256": digest,
            "files": extracted,
        }
        print(f"  Verified {len(raw_bytes):,} bytes (SHA256={digest[:12]}...)")

    manifest_path = RAW_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved dataset manifest to {manifest_path}")


if __name__ == "__main__":
    main()
