"""Download and verify publicly available benchmark datasets into organized folders."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Any

DATASETS: Dict[str, Dict[str, Any]] = {
    "bike_sharing": {
        "name": "UCI Bike Sharing Dataset (ID 275)",
        "domain": "Urban Mobility & Demand Telemetry",
        "url": "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        "landing_url": "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
        "citation": "Fanaee-T & Gama (2013), Progress in Artificial Intelligence",
    },
    "beijing_pm25": {
        "name": "UCI Beijing PM2.5 Air Quality Dataset (ID 381)",
        "domain": "Environmental IoT Sensor Telemetry (Natural Missingness & Drift)",
        "url": "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip",
        "landing_url": "https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data",
        "citation": "Liang et al. (2015), Proc. Royal Society A",
    },
    "electricity_elec2": {
        "name": "Australian NSW Electricity Market (ELEC2, OpenML ID 151)",
        "domain": "Energy Grid & Temporal Concept Drift",
        "url": "https://maxhalford.github.io/files/datasets/electricity.zip",
        "landing_url": "https://www.openml.org/d/151",
        "citation": "Harries (1999) / Gama et al. (2004)",
    },
    "adult_income": {
        "name": "UCI Adult Census Income Dataset (ID 2)",
        "domain": "Socio-Economic Tabular Data (Demographic Shift & Natural Missingness)",
        "url": "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "landing_url": "https://archive.ics.uci.edu/dataset/2/adult",
        "citation": "Becker & Kohavi (1996), UCI ML Repository",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_url(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Academic Research Downloader)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent / "01_Raw_Datasets"
    root.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {}

    for key, info in DATASETS.items():
        folder = root / key
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {info['name']} -> {folder} ...")
        raw_bytes = download_url(info["url"])
        digest = sha256_bytes(raw_bytes)

        archive_path = folder / Path(info["url"].split("/")[-1]).name
        archive_path.write_bytes(raw_bytes)
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            zf.extractall(folder)
            extracted_files = zf.namelist()

        manifest[key] = {
            "name": info["name"],
            "domain": info["domain"],
            "download_url": info["url"],
            "landing_url": info["landing_url"],
            "citation": info["citation"],
            "size_bytes": len(raw_bytes),
            "sha256": digest,
            "files": sorted(set(extracted_files)),
        }
        print(f"  Done ({len(raw_bytes):,} bytes, SHA256={digest[:12]}...)")

    manifest_path = root / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
