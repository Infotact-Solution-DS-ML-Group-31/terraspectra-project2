# TerraSpectra — Final Submission Checklist

**Project:** Project 2 — TerraSpectra (Hyperspectral Crop Disease Forecasting)  
**Organization:** Infotact Solutions  
**Reference ID:** `ITS/DSML/1574`  
**Target Branch:** `aniket-m3`  
**Due Date:** 10 Dec 2026  

---

## 1. Code Quality & Automated Test Suite
- [ ] Confirm Python 3.11 virtual environment (`.venv`) has all Pure-Python dependencies installed (`requirements.txt`).
- [ ] Run the full unit and integration test suite cleanly with zero failures:
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover tests -v
  ```
- [ ] Verify OpenAPI contract routes (`/health`, `/api/v1/models`, `/api/v1/forecast`, `/api/v1/benchmark`, `/api/v1/hotspots`) pass in `test_api_contract.py`.

---

## 2. Pre-Demo & Live Runtime Verification
- [ ] Execute pre-flight verification script and confirm `[PASS]` output:
  ```powershell
  .\.venv\Scripts\python.exe -m scripts.verify_demo
  ```
- [ ] Export a fresh mentor review JSON snapshot:
  ```powershell
  .\.venv\Scripts\python.exe -m scripts.export_review_snapshot
  ```
- [ ] Verify Streamlit + PyDeck 3D GIS Dashboard launches cleanly (`python -m streamlit run app.py`).
- [ ] Verify FastAPI microservice serves interactive docs at `http://127.0.0.1:8000/docs` (`uvicorn src.api.main:app --reload`).

---

## 3. Dual-Remote Git Synchronization
- [ ] Review working tree changes (`git status`, `git diff`) and commit cleanly on branch `aniket-m3`.
- [ ] Confirm `20+` consistent commit days on `aniket-m3`.
- [ ] Push branch `aniket-m3` to **both** remotes:
  ```powershell
  git push origin aniket-m3
  git push personal aniket-m3
  ```

---

## 4. Infotact Dashboard Submission Deliverables
- [ ] Verify `20+` commit days logged on the repository history.
- [ ] Submit **Week 1–4 progress write-ups** covering data simulation/PCA, 3D-CNN + ViT, FastAPI/tiling, and Streamlit 3D GIS + exports.
- [ ] Upload **Final Review Presentation** (`PPTX` / `PDF`) summarizing architecture, biophysical indices, and model benchmarks (`docs/PROJECT_REPORT.md`, `docs/MID_REVIEW_BRIEF.md`, `docs/VIVA_QA.md`).
- [ ] Record and upload the **Final Project Walkthrough Video** demonstrating CLI, FastAPI Swagger UI, and live Streamlit + PyDeck 3D crop disease forecasting.
