# TerraSpectra: Hyperspectral Crop Disease Forecasting

TerraSpectra is an advanced geospatial AI framework for early-stage crop disease detection and pre-symptomatic fungal blight forecasting using continuous imaging spectrometer datacubes and hybrid deep learning models.

---

## 100% Pure-Python Architecture

TerraSpectra employs a **100% Pure-Python stack**, eliminating Node.js, npm, and separate JavaScript frontend runtimes (such as React and Deck.gl wrappers) in favor of a unified, high-performance Python ecosystem.

```
+-----------------------------------------------------------------------------------+
|                           100% PURE-PYTHON ARCHITECTURE                           |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  +-------------------------------------+   +-----------------------------------+  |
|  |     Interactive Geospatial UI       |   |       High-Throughput API         |  |
|  |        Streamlit + PyDeck           |   |       FastAPI + Uvicorn           |  |
|  |  (GPU-accelerated WebGL layers,     |<->|   (REST endpoints, Pydantic v2,   |  |
|  |   spatial blight risk heatmap)      |   |    async inference streaming)     |  |
|  +-------------------------------------+   +-----------------------------------+  |
|                     ^                                        ^                    |
|                     |                                        |                    |
|                     +-------------------+--------------------+                    |
|                                         |                                         |
|  +-----------------------------------------------------------------------------+  |
|  |                             Deep Learning Engine                            |  |
|  |                         PyTorch 2.x + TorchVision                           |  |
|  |  - SpectralSpatial3DCNN: 3D spatial-spectral local feature extraction       |  |
|  |  - SpatialVisionTransformer: Multi-head attention for field-wide context   |  |
|  |  - HybridSpectralSpatialViT: End-to-end 3D-CNN + ViT fusion segmentation   |  |
|  +-----------------------------------------------------------------------------+  |
|                                         ^                                         |
|                                         |                                         |
|  +-----------------------------------------------------------------------------+  |
|  |                      Tier 1 Geospatial & Data Pipeline                      |  |
|  |                          NumPy + Scikit-Learn                               |  |
|  |  - HyperspectralCube: 224-band continuous sensor simulation (400-2500 nm)   |  |
|  |  - SpectralPCAReducer: Fast dimensionality reduction (>=95% variance)      |  |
|  |  - HyperspectralPatchDataset: 3D spatial-spectral patch slicing & batching  |  |
|  +-----------------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------------+
```

### Key Rationale & Benefits of Pure Python:
- **Zero-Serialization Overhead**: PyTorch inference output tensors and NumPy geospatial grids directly feed into PyDeck layer specifications without JSON round-tripping or cross-language marshaling.
- **Unified Dependency Management**: A single Python virtual environment (`requirements.txt` / `pyproject.toml`) manages the full application lifecycle. No `package.json`, Node.js engines, or npm builds required.
- **Scientific Geospatial Native**: Full compatibility with the Python scientific stack (NumPy, SciPy, PyTorch, Scikit-learn, GDAL/Shapely/PyProj).
- **Rapid Prototyping & Production Parity**: Interactive Streamlit dashboards share the exact model instances, weights, and preprocessors as the FastAPI production microservice.

---

## Technology Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Frontend & Visualization** | **Streamlit** + **PyDeck** | Interactive field explorer, 3D WebGL crop health layers, spectral profile inspection |
| **Backend API** | **FastAPI** + **Uvicorn** + **Pydantic** | High-performance asynchronous inference endpoints and data validation |
| **Deep Learning** | **PyTorch** | 3D-CNN, Spatial Vision Transformer, and Hybrid neural architectures |
| **Geospatial & Spectral Preprocessing** | **NumPy** + **Scikit-Learn** | 224-band datacube simulation, spectral curve modeling, and PCA dimensionality reduction |
| **Testing & CI** | **pytest** + **unittest** | Comprehensive unit, integration, and backpropagation test suites |

---

## Repository Structure

```
TerraSpectra/
├── .gitignore                      # Git ignore for venv, cache, and raw data
├── pyproject.toml                  # PEP 518/621 build configuration
├── requirements.txt                # 100% Pure-Python dependencies
├── README.md                       # Project architecture and documentation
├── src/
│   ├── __init__.py
│   ├── api/                        # FastAPI microservices & endpoint routers
│   │   └── __init__.py
│   ├── data/                       # Geospatial & hyperspectral data pipelines
│   │   ├── __init__.py
│   │   ├── cube_loader.py          # HyperspectralCube dataclass & synthetic sensor simulator
│   │   ├── pca_reducer.py          # SpectralPCAReducer (224 bands -> 15 components)
│   │   └── dataset.py              # HyperspectralPatchDataset for PyTorch DataLoader
│   ├── gis/                        # Geospatial coordinate systems & GeoJSON handlers
│   │   └── __init__.py
│   └── models/                     # Deep learning architectures
│       ├── __init__.py
│       ├── cnn3d.py                # SpectralSpatial3DCNN (3D Conv + spectral depth pooling)
│       ├── vit.py                  # SpatialVisionTransformer (Multi-head attention on 2D maps)
│       └── hybrid.py               # HybridSpectralSpatialViT (3D-CNN + ViT fusion)
└── tests/
    ├── __init__.py
    ├── test_api/                   # API test suite
    │   └── __init__.py
    ├── test_data/                  # Data ingestion & PCA compression tests
    │   ├── __init__.py
    │   └── test_cube_loader.py
    └── test_models/                # PyTorch model forward, backward & batching tests
        ├── __init__.py
        ├── test_cnn3d.py
        └── test_vit.py
```

---

## Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-org/TerraSpectra.git
   cd TerraSpectra
   ```

2. **Set up a Python 3.11+ virtual environment**:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate   # Windows
   # source .venv/bin/activate # Linux / macOS
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Quickstart

Activate your virtual environment (`.\.venv\Scripts\activate` on Windows) and run any TerraSpectra component:

1. **Run the Full Test Suite**:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover tests -v
   ```

2. **Launch the Streamlit + PyDeck 3D GIS Dashboard**:
   ```powershell
   python -m streamlit run app.py
   ```

3. **Start the FastAPI Microservice**:
   ```powershell
   .\.venv\Scripts\uvicorn.exe src.api.main:app --reload --port 8000
   ```

4. **Run the CLI Pipeline**:
   ```powershell
   python -m src.cli --height 64 --width 64 --model hybrid --output summary.json
   ```

5. **Train Demo Checkpoint & Generate Sample Cubes (Optional)**:
   ```powershell
   python scripts/train_demo_model.py --model hybrid --epochs 3
   python scripts/generate_sample_cubes.py
   ```

For deeper architectural details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [RELEASE_NOTES.md](RELEASE_NOTES.md), and [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md).

---

## Project Completion & Verification

TerraSpectra v1.0.0 is complete and verified on branch `aniket-m3` with a unified **100% Pure-Python stack** (`PyTorch + FastAPI + Streamlit + PyDeck`):

- **End-to-End Pipeline**: Hyperspectral cube simulation & `.npy`/`.npz` ingestion (`cube_loader.py`, `validator.py`) → spectral PCA compression (`pca_reducer.py`) → `SpectralSpatial3DCNN` & `HybridSpectralSpatialViT` segmentation → sliding-window tiling inference (`tiling.py`) → biophysical analysis, hotspot extraction, & advisory reporting (`spectral_index.py`, `geospatial.py`, `export_utils.py`, `report_generator.py`).
- **Automated Test Suite**: Comprehensive unit, integration, OpenAPI contract, and end-to-end tests (`python -m unittest discover tests -v`) alongside pre-flight demo verification (`python -m scripts.verify_demo`).
- **CLI & Docker Readiness**: Standalone CLI runner (`python -m src.cli`), PowerShell launcher (`scripts/run_local.ps1`), and reproducible `python:3.11-slim` `Dockerfile` exposing FastAPI (`8000`) and Streamlit (`8501`).
