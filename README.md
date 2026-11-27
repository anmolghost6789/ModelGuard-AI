# Proactive Tabular Model Failure Prediction via Multi-Signal Telemetry

> Label-free ML model failure prediction integrating **Data Quality**, **Distribution Shift**, **Predictive & Epistemic Uncertainty**, and **Local Perturbation Flip Stability**.

---

## Clean Serial Directory Architecture

```text
ModelGuard-AI-main/
├── 01_Raw_Datasets/                      # Deduplicated original UCI & OpenML datasets + dataset_manifest.json
│   ├── adult_income/
│   ├── beijing_pm25/
│   ├── bike_sharing/
│   └── electricity_elec2/
├── 02_Processed_Datasets/                # Cleaned, leakage-audited splits & fitted preprocessors
│   ├── instance_telemetry/               # Conference paper zero-leakage splits (Adult, Beijing PM2.5, ELEC2)
│   └── batch_monitoring/                 # Extended batch-monitoring splits & JSON audit reports (4 datasets)
├── 03_Source_Code/                       # Modular Python codebase, interactive UI & automated unit tests
│   ├── pipeline/                         # Serial conference workflow (01_download .. 05_generate_figures)
│   ├── src/                              # Core library modules (data_pipeline, quality, drift, uncertainty, framework)
│   ├── dashboard/                        # Interactive Streamlit dashboard (dashboard_app.py)
│   └── tests/                            # Automated unit test suite (25 tests passing)
├── 04_Experiments/                       # Batch runner (run_batch_experiments.py) & saved .joblib models
├── 05_Results/                           # Verified CSV, JSON, LaTeX tables & 300-DPI PNG/PDF figures
│   ├── instance_telemetry_tables/
│   ├── instance_telemetry_figures/
│   ├── batch_monitoring_tables/
│   └── batch_monitoring_figures/
├── 06_Research_Paper/                    # Final IEEE conference paper (.tex, .pdf) & dynamic PDF builder
│   ├── submission_paper.tex
│   ├── submission_paper.pdf
│   └── build_submission_pdf.py
├── 07_References/                        # Unified verified BibTeX (references.bib) & literature catalog
├── 08_Documentation/                     # Setup walkthrough & verified peer-reviewed conference venue guide
├── app.py                                # Root entrypoint delegating to 03_Source_Code/dashboard/dashboard_app.py
├── run_app.bat                           # Windows Streamlit launcher
└── requirements.txt                      # Python dependencies
```

---

## Verified Conference Findings (Random Forest Primary, Mixed Stream)

| Dataset | Baseline MSP AUROC | Shift-Only AUROC | Uncertainty-Only AUROC | Proposed Meta-XGB AUROC (`p` vs. MSP) | MSP -> Meta-XGB AURC | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adult Income** | `0.8057` | `0.6706` | `0.8206` | **`0.8256`** (`p=0.002`) | `0.0681 -> 0.0635` | `0.1662 ms` |
| **Beijing PM2.5** | `0.6906` | `0.5914` | `0.6699` | **`0.6983`** (`p=0.00998`) / **`0.7093` Meta-LR** (`p=0.002`) | `0.1688 -> 0.1603` / **`0.1576` Meta-LR** | `0.1792 ms` |
| **Electricity ELEC2** | `0.5886` | `0.5144` | `0.5621` | **`0.6319`** (`p=0.002`) | `0.2384 -> 0.2156` (`-9.6%`) | `0.1871 ms` |

---

## Quickstart & Exact Reproduction

```powershell
# 1. Verify unit tests
python -m unittest discover -s 03_Source_Code/tests -v

# 2. Run the conference telemetry pipeline end-to-end
python 03_Source_Code/pipeline/02_preprocess_datasets.py
python 03_Source_Code/pipeline/04_run_experiments.py
python 03_Source_Code/pipeline/05_generate_figures.py
python 06_Research_Paper/build_submission_pdf.py

# 3. (Optional) Re-run batch monitoring benchmarks or launch the interactive UI
python 04_Experiments/run_batch_experiments.py
streamlit run 03_Source_Code/dashboard/dashboard_app.py
```

For full beginner guidance and verified peer-reviewed venue recommendations, see [setup_and_guide.md](08_Documentation/setup_and_guide.md) and [conference_submission_guide.md](08_Documentation/conference_submission_guide.md).
