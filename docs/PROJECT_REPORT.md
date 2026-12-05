# TerraSpectra: Hyperspectral Crop Disease Forecasting Engine

**Organization:** Infotact Solutions — Project 2  
**Reference ID:** `ITS/DSML/1574`  
**Version:** `1.0.0` (100% Pure-Python Stack)  

---

## 1. Problem Statement & Hyperspectral Imaging Background

Fungal blight and foliar pathogens degrade internal leaf cellular structure and chlorophyll efficiency days before visible chlorosis or wilting appears in standard 3-channel RGB photography. By the time an outbreak is visible to the naked eye, spore dispersal across neighboring rows often requires broad-spectrum chemical treatment.

**TerraSpectra** addresses early, pre-symptomatic crop disease detection using continuous **imaging spectroscopy** (hyperspectral cubes with 224 narrow bands spanning **400–2500 nm**, modeled after NASA Hyperion / ESA CHIME / PRISMA sensors). Subtle absorption shifts in the **red-edge transition (700–750 nm)** reveal cellular collapse early, allowing precision spot-spraying before yield loss spreads.

---

## 2. System Architecture (100% Pure-Python Stack)

TerraSpectra eliminates separate JavaScript/Node.js build chains in favor of a unified Pure-Python scientific, deep learning, API, and 3D WebGL GIS stack:

```text
[CubeLoader (224xHxW)]
        │
        ├──► [validate_cube_quality] ──► NaN/Inf, Dead Band, Wavelength Checks
        ├──► [Biophysical Indices]   ──► NDVI & Red-Edge Stress + Spectral Profiles
        │
        ▼
[SpectralPCAReducer (15xHxW)]        ──► >=95% Explained Variance
        │
        ▼
[HybridSpectralSpatialViT]           ──► Local 3D-CNN + Global ViT Self-Attention
        │
        ▼
[Sliding-Window Tiling Inference]    ──► Reflection/Edge Padded Blending
        │
        ▼
[FastAPI REST Microservice] ◄──────► [Streamlit + PyDeck 3D GIS Dashboard & CLI]
```

---

## 3. Key Modules, Evaluation Metrics & Biophysical Indices

### 3.1 Data Ingestion & Spectral Compression (`src/data/`)
- **`cube_loader.py`**: Defines the frozen `HyperspectralCube` dataclass, the 224-band synthetic sensor simulator (`generate_synthetic_hyperspectral_cube`), and `.npy`/`.npz` byte-stream ingestion (`load_cube_from_bytes`).
- **`validator.py`**: `validate_cube_quality` audits numerical integrity (`NaN`/`Inf`), zero-variance dead bands, reflectance bounds, and monotonic wavelength spacing (`400–2500 nm`).
- **`pca_reducer.py`**: `SpectralPCAReducer` compresses 224 correlated bands down to 15 orthogonal components while preserving $>95\%$ cumulative variance.
- **`dataset.py`**: `HyperspectralPatchDataset` slices `(1, C, P, P)` spatial-spectral patches and `(P, P)` binary masks for `DataLoader` training.

### 3.2 Spectral-Spatial Deep Learning (`src/models/`)
- **`cnn3d.py` (`SpectralSpatial3DCNN`)**: Two `Conv3d` + `BatchNorm3d` + `GELU` blocks followed by spectral mean pooling and a `1x1` 2D classifier.
- **`vit.py` (`SpatialVisionTransformer`)**: Splits 2D feature maps into patches, adds learnable positional embeddings, applies multi-head `TransformerEncoder` self-attention, and upsamples back to full resolution.
- **`hybrid.py` (`HybridSpectralSpatialViT`)**: Fuses local 3D-CNN spectral-spatial textures with global ViT spatial context.
- **`train.py`, `checkpoint.py`, & `benchmark.py`**: CPU-friendly `AdamW` training loop, portable `.pt` checkpoint persistence (`save_model_checkpoint`, `load_model_checkpoint`), and parameter/latency profiling (`compare_architectures`).

### 3.3 Segmentation Evaluation Metrics (`src/models/metrics.py`)
- **IoU (Intersection over Union / Jaccard Index)**: `TP / (TP + FP + FN)` on the disease class, penalizing both false alarms and missed lesions.
- **Dice (F1 Score)**: `2 * TP / (2 * TP + FP + FN)`, balancing precision and recall on sparse infected regions.
- **Pixel Accuracy**: `(TP + TN) / Total`, tracking overall field-wide classification correctness.

### 3.4 Biophysical Indices & Geospatial Exports (`src/analysis/`)
- **`spectral_index.py`**:
  - **NDVI**: `(NIR - Red) / (NIR + Red + eps)` (670 nm & 800 nm) tracking overall canopy vigor.
  - **Red-Edge Stress**: `(NIR - RedEdge) / (NIR + RedEdge + eps)` (710 nm & 800 nm) capturing early chlorophyll breakdown.
  - **`compute_spectral_signatures`** & **`summarize_field_health`**: Full 400–2500 nm signature comparison and severity classification (`Low`, `Moderate`, `High`).
- **`geospatial.py`**, **`report_generator.py`**, & **`export_utils.py`**: 3D PyDeck column grid transformation (`raster_to_geogrid`), multi-day spread modeling (`simulate_temporal_spread`), Markdown agronomic advisory reports (`generate_advisory_report`), and ranked drone spot-spraying exports (`extract_top_hotspots`, `hotspots_to_csv`, `forecast_to_json`).

---

## 4. Deployment & Verification Summary

- **FastAPI Microservice (`src/api/main.py`)**: Exposes `GET /health`, `GET /api/v1/models`, `POST /api/v1/forecast` (auto-loading trained demo weights via `get_model_for_inference`), `GET /api/v1/benchmark`, and `POST /api/v1/hotspots`.
- **Interactive UI & CLI**: Pure-Python **Streamlit + PyDeck** 3D GIS explorer (`app.py`) with upload support, 3D column layer, spectral curve chart, hotspot table, and exports; paired with `python -m src.cli`.
- **Containerization (`Dockerfile`, `.dockerignore`, `scripts/run_local.ps1`)**: Reproducible `python:3.11-slim` Docker image exposing FastAPI (`8000`) and Streamlit (`8501`).
- **Pre-Flight & Automated Test Suite**: `python -m scripts.verify_demo` executes dependency checks and an end-to-end smoke test; the `unittest` suite (`tests/`) validates data integrity, backpropagation, tiling, API schemas, CLI flags, exports, and deployment configs.
