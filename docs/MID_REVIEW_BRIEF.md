# TerraSpectra — Mid-Review Technical Brief

## 1. Project Goal & Pure-Python Stack
**TerraSpectra** (`Infotact Solutions Project 2`, Ref `ITS/DSML/1574`) forecasts early, pre-symptomatic crop fungal blight from 224-band hyperspectral imagery (400–2500 nm) and presents actionable 3D geospatial maps for targeted intervention.

- **100% Pure-Python Stack**: `PyTorch` + `NumPy` + `Scikit-Learn` + `FastAPI` + `Streamlit` + `PyDeck` (zero Node.js / React build overhead).

---

## 2. Week 1–2 Core Modules (Data, Deep Learning & Biophysical Analysis)
- **`src/data/cube_loader.py`**: `HyperspectralCube` dataclass, 224-band canopy simulator (`generate_synthetic_hyperspectral_cube`), and `.npy`/`.npz` upload loader (`load_cube_from_bytes`).
- **`src/data/pca_reducer.py`**: `SpectralPCAReducer` compresses 224 spectral bands into 15 components while preserving $>95\%$ explained variance.
- **`src/data/dataset.py`**: `HyperspectralPatchDataset` slices `(1, C, P, P)` spatial-spectral patches and `(P, P)` masks for `DataLoader`.
- **`src/models/cnn3d.py`**, **`vit.py`**, & **`hybrid.py`**:
  - `SpectralSpatial3DCNN`: Local 3D spatial-spectral convolutions + spectral pooling.
  - `SpatialVisionTransformer`: Global patch attention across the canopy raster.
  - `HybridSpectralSpatialViT`: Fuses 3D-CNN local features with ViT global context.
- **`src/models/metrics.py` & `train.py`**: CPU training loop (`run_training` with `AdamW`) and `iou_score`, `dice_score`, `evaluate_segmentation`.
- **`src/analysis/spectral_index.py`**: Computes `NDVI`, `Red-Edge Stress`, 400–2500 nm canopy profiles, and `summarize_field_health`.

---

## 3. Week 3–4 Progress (API, Geospatial UI, Validation & Exports)
- **`src/api/tiling.py`**: `predict_full_raster` performs reflection/edge-padded sliding-window inference across arbitrary raster dimensions.
- **`src/api/main.py`**: FastAPI microservice exposing `/health`, `/api/v1/models`, `/api/v1/forecast` (auto-loading trained checkpoints), `/api/v1/benchmark`, and `/api/v1/hotspots`.
- **`app.py`**: Interactive Streamlit + PyDeck 3D WebGL GIS dashboard with synthetic/uploaded cubes, multi-day spread timeline, spectral curve inspection, model benchmarking tab, CSV/JSON/Markdown exports, and top spot-spraying hotspots.
- **`src/analysis/export_utils.py` & `report_generator.py`**: Ranked drone spot-spraying hotspot extraction (`extract_top_hotspots`), CSV/JSON exports, and severity-tailored Markdown agronomic reports.
- **`src/data/validator.py`**: `validate_cube_quality` checks `NaN`/`Inf`, zero-variance dead bands, reflectance bounds, and wavelength monotonicity.

---

## 4. Live Demo Commands
Run all commands from the project root (`TerraSpectra`) with the virtual environment active:

```powershell
# 1. Run the full automated unit & integration test suite
.\.venv\Scripts\python.exe -m unittest discover tests -v

# 2. Run pre-flight dependency & end-to-end smoke verification
.\.venv\Scripts\python.exe -m scripts.verify_demo

# 3. Export JSON mid-review metrics & benchmark snapshot
.\.venv\Scripts\python.exe -m scripts.export_review_snapshot

# 4. Launch the Streamlit + PyDeck 3D GIS Dashboard
.\.venv\Scripts\python.exe -m streamlit run app.py

# 5. Start the FastAPI inference microservice
.\.venv\Scripts\uvicorn.exe src.api.main:app --reload --port 8000
```
