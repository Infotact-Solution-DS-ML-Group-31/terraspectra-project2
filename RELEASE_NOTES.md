# TerraSpectra v1.0.0 — Release Notes

**TerraSpectra** is a 100% Pure-Python Hyperspectral Crop Disease Forecasting Engine for early, pre-symptomatic fungal blight detection, multi-day spatial spread modeling, and interactive 3D WebGL geospatial visualization.

---

## Highlights & Core Modules

### 1. Data & Spectral Compression (`src/data/`)
- **`cube_loader.py`**: Defines the immutable `HyperspectralCube` dataclass (`(C, H, W)` float32 reflectance + wavelength metadata), synthetic 224-band (400–2500 nm) canopy simulator (`generate_synthetic_hyperspectral_cube`) with pre-symptomatic red-edge stress injection, and safe `.npy`/`.npz` byte-buffer ingestion (`load_cube_from_bytes`).
- **`pca_reducer.py`**: `SpectralPCAReducer` compresses 224 continuous spectral bands down to 15 principal components while retaining $>95\%$ cumulative explained variance.
- **`dataset.py`**: `HyperspectralPatchDataset` slices 3D spatial-spectral patches `(1, C, P, P)` and segmentation masks `(P, P)` for PyTorch `DataLoader` batching.

### 2. Deep Learning Models (`src/models/`)
- **`cnn3d.py`**: `SpectralSpatial3DCNN` extracts local 3D spatial-spectral features via `Conv3d` + `BatchNorm3d` + `GELU` blocks and spectral mean pooling.
- **`vit.py`**: `SpatialVisionTransformer` captures long-range spatial context across field patches using learnable positional embeddings and multi-head `TransformerEncoder` layers.
- **`hybrid.py`**: `HybridSpectralSpatialViT` fuses local 3D-CNN features with global ViT self-attention for pixel-level disease probability segmentation.
- **`train.py` & `metrics.py`**: CPU-friendly `AdamW` + `CrossEntropyLoss` training pipeline (`TrainConfig`, `run_training`) paired with `iou_score`, `dice_score`, `compute_confusion_counts`, and `evaluate_segmentation`.
- **`checkpoint.py` & `benchmark.py`**: Portable `.pt` model persistence (`save_model_checkpoint`, `load_model_checkpoint`) and side-by-side latency/parameter profiling (`count_trainable_parameters`, `benchmark_model`, `compare_architectures`).

### 3. Biophysical & Geospatial Analysis (`src/analysis/`)
- **`spectral_index.py`**: Computes `compute_ndvi`, `compute_red_edge_stress`, `compute_spectral_signatures` (400–2500 nm healthy vs. infected canopy profiles), and `summarize_field_health`.
- **`geospatial.py`**: Converts 2D probability/index rasters into PyDeck-ready 3D column records (`raster_to_geogrid`) and models multi-day epidemic spread (`simulate_temporal_spread`).
- **`report_generator.py`**: `generate_advisory_report` produces downloadable Markdown agronomic reports tailored to `Low`, `Moderate`, and `High` severity levels.

### 4. Inference API, CLI & 3D GIS Dashboard
- **`src/api/tiling.py`**: `TilingConfig` and `predict_full_raster` perform reflection/edge-padded overlapping sliding-window inference and blend-stitching for arbitrary raster sizes.
- **`src/api/schemas.py` & `src/api/main.py`**: FastAPI microservice with Pydantic v2 validation exposing `GET /health`, `GET /api/v1/models`, `POST /api/v1/forecast` (with automatic demo checkpoint loading via `get_model_for_inference`), and `GET /api/v1/benchmark`.
- **`src/cli.py`**: Full-pipeline CLI (`python -m src.cli`) with JSON report export.
- **`app.py`**: Pure-Python Streamlit + PyDeck 3D GIS dashboard supporting synthetic cubes, `.npy`/`.npz` uploads, optional FastAPI backend mode, spectral reflectance charts, CSV/Markdown exports, and live model benchmarking.
- **`Dockerfile` & `scripts/`**: Containerization (`python:3.11-slim`), PowerShell launcher (`scripts/run_local.ps1`), demo trainer (`scripts/train_demo_model.py`), and sample `.npz` generator (`scripts/generate_sample_cubes.py`).
