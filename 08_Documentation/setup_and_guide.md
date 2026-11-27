# Project Setup, Structure & Beginner Guide

Welcome! This guide explains the organized **ModelGuard-AI / Proactive Tabular Failure Prediction** repository in simple English—why every numbered folder exists and how to run every part of the project cleanly.

---

## 1. Numbered Project Structure (`01`–`08`)

| Folder | Contents |
| :--- | :--- |
| [01_Raw_Datasets/](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/01_Raw_Datasets/) | Deduplicated public datasets (`adult_income`, `beijing_pm25`, `bike_sharing`, `electricity_elec2`) + verified [dataset_manifest.json](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/01_Raw_Datasets/dataset_manifest.json). |
| [02_Processed_Datasets/](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/02_Processed_Datasets/) | Cleaned splits & fitted preprocessors separated cleanly into `instance_telemetry/` (conference paper) and `batch_monitoring/` (dashboard & batch suite). |
| [03_Source_Code/](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/03_Source_Code/) | Serial research pipeline (`pipeline/01_...` to `05_...`), modular package (`src/`), Streamlit dashboard (`dashboard/dashboard_app.py`), and unit tests (`tests/`). |
| [04_Experiments/](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/04_Experiments/) | Batch experiment runner (`run_batch_experiments.py`) and trained serialized `.joblib` models (`saved_models/`). |
| [05_Results/](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/05_Results/) | All CSV, JSON, and LaTeX result tables plus 300-DPI PNG/PDF figures (`instance_telemetry_*` & `batch_monitoring_*`). |
| [06_Research_Paper/](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/06_Research_Paper/) | Final conference manuscript LaTeX (`submission_paper.tex`), compiled IEEE PDF (`submission_paper.pdf`), and PDF builder (`build_submission_pdf.py`). |
| [07_References/](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/07_References/) | Unified verified BibTeX database (`references.bib`) and reference summary (`references_guide.md`). |
| [08_Documentation/](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/08_Documentation/) | This setup guide and [conference_submission_guide.md](file:///c:/Users/anmol/Downloads/Compressed/ModelGuard-AI-main/ModelGuard-AI-main/08_Documentation/conference_submission_guide.md). |

---

## 2. How to Setup and Run Everything

Run all commands from the project root (`ModelGuard-AI-main/`):

### Step 1: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 2: Run Unit Tests
```powershell
python -m unittest discover -s 03_Source_Code/tests -v
```

### Step 3: Reproduce the Conference Pipeline (`01` -> `05` & PDF)
```powershell
python 03_Source_Code/pipeline/01_download_datasets.py      # Optional: datasets already cached in 01_Raw_Datasets/
python 03_Source_Code/pipeline/02_preprocess_datasets.py
python 03_Source_Code/pipeline/04_run_experiments.py
python 03_Source_Code/pipeline/05_generate_figures.py
python 06_Research_Paper/build_submission_pdf.py
```

### Step 4: Launch the Interactive Research Dashboard
```powershell
streamlit run 03_Source_Code/dashboard/dashboard_app.py
```
(Or run `app.py` / double-click `run_app.bat` on Windows.) Then open `http://localhost:8501`.
