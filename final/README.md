# DefectIQ — software quality intelligence
BITS College group final project | NASA JM1 and CM1 | December 2026

## Start on Windows (Python 3.11–3.13 recommended)
1. In a GitHub clone, change into the final/ directory. For the standalone ZIP, extract to a normal folder; do not run from inside the archive.
2. Open PowerShell in the extracted DefectIQ folder.
3. Run `py -3.12 -m venv .venv` (or `python -m venv .venv` if Python 3.12 is not installed).
4. Run `.venv\Scripts\python.exe -m pip install -r requirements.txt`. Requires internet once for dependencies.
5. Run `.venv\Scripts\python.exe server.py`. Open http://127.0.0.1:8765 in your browser. The app thereafter runs locally without internet. Keep the terminal open.
6. To stop: Ctrl+C.

Alternatively use `run_demo.bat` after installing dependencies. Mac/Linux: use `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt`, then `.venv/bin/python server.py`.

## Short demo
- Overview: explain the recall/accuracy tradeoff and 20% review allocation.
- Dataset explorer: compare JM1 and CM1, ID excluded from features, examine raw data and plots.
- Model laboratory: show nested validation, candidate selection and importance.
- Defect predictor: Load CM1 example, Analyze module. Explain score and threshold (not a calibrated probability).
- Batch analysis: upload data/cm1.csv; rank and export all 498 records. This scoring demo includes two overlapping profiles that the external benchmark excludes.
- Evidence & reports: show model identity and external results.

## Research files
- Notebook: launch `.venv\Scripts\python.exe -m jupyter notebook` from this folder and open the included .ipynb. Existing outputs are retained. Full re-execution may take a few minutes or longer depending on hardware.
- analysis.py: actual model comparison and data analysis; run from this folder.
- docs/: final research report (Word + PDF), defense guide, feature dictionary.
- results/: CSV evaluation evidence and figures.
- model.py: final inference pipeline and deterministic refit.
- server.py and app/: HTTP API and browser interface.
- verify_api.py: run with same interpreter; verifies live HTTP and reproduces the external benchmark.
- test_app.py: optional Playwright UI test. Install playwright and Chromium before running; browser test is pending because Chromium was not available in the authoring environment. It uses Playwright's installed Chromium by default.

## Important
This is a research prototype, not a production deployment or safety certification. The threshold prioritizes recall and has low precision and accuracy. CM1 was previously analyzed, so it is not a newly collected blind benchmark. Do not use the provided scores as calibrated probabilities or skip mandatory tests. Only load the included trusted joblib model. If the pinned scikit-learn version is unavailable, use a compatible Python version; rerunning model.py with different dependencies requires rechecking evidence.

## Instructor-requested supplementary study
- Open DefectIQ_Final_Notebook.ipynb for the updated evidence.
- Run python validation_study.py to re-run the actual five-model grouped comparison and complexity measurements. The complete run takes several minutes. Existing results/teacher_*.csv and protocol JSON are included.
- Model laboratory now displays the training vs validation evidence, learning curve and complexity.
- Report: docs/DefectIQ_Final_Research_Report.docx and PDF. Complete group details before submission.
- Presentation: docs/DefectIQ_Defense_Evidence_Edition.pptx (speaker notes) and PDF. Editable Slides: https://chatgpt.com/space/page_dcebf28a25e481918b8295a905deb466.
- Rehearsal: docs/Presentation_Defense_Guide.md.
- Optimization checkpoint: the newer procedure was rejected; the existing inference pipeline is retained.
