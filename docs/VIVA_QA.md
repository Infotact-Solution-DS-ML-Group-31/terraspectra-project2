# TerraSpectra — Viva Questions & Answers

### 1. What is a hyperspectral cube vs. an RGB image?
An RGB image captures only **3 broad color channels** (Red, Green, Blue) per pixel. A hyperspectral cube captures **hundreds of narrow, contiguous spectral bands** (in TerraSpectra, 224 bands spanning 400–2500 nm from visible light into Near-Infrared and Short-Wave Infrared) at every pixel, forming a 3D `(Bands, Height, Width)` tensor that reveals subtle biochemical and cellular plant properties invisible to the naked eye.

### 2. Why use PCA (`224` -> `15` bands) before the neural network?
Adjacent hyperspectral bands are highly correlated and redundant. Feeding 224 raw channels directly into a 3D-CNN increases memory usage, training time, and overfitting risk. Applying Principal Component Analysis (`SpectralPCAReducer`) compresses 224 bands down to 15 uncorrelated components while preserving over 95% of spectral variance, making CPU training and inference fast and lightweight.

### 3. Why combine a 3D-CNN with a Vision Transformer (`HybridSpectralSpatialViT`)?
A **3D-CNN** (`SpectralSpatial3DCNN`) excels at extracting fine-grained local spatial textures and spectral gradients across neighboring wavelengths, whereas a **Vision Transformer** (`SpatialVisionTransformer`) uses multi-head self-attention to model long-range spatial relationships across the entire farm field. Combining both lets the model detect localized early blight lesions while understanding broader field-wide infection patterns.

### 4. How do NDVI and Red-Edge Stress detect disease early?
**NDVI** (`(NIR - Red) / (NIR + Red)`) measures overall green biomass and canopy vigor, which often stays normal during the earliest stages of fungal infection. **Red-Edge Stress** (`(NIR - RedEdge) / (NIR + RedEdge)` around 710 nm) targets the steep chlorophyll transition zone, where cellular breakdown causes an early reflectance drop before visible wilting or yellowing appears.

### 5. Why is sliding-window tiling (`tiling.py`) needed for large farm rasters?
Deep learning segmentation models require fixed-size spatial inputs or bounded memory during inference. `predict_full_raster` pads arbitrary `(H, W)` rasters with reflection/edge padding, slices overlapping `16x16` patches, runs batched inference, and averages overlapping predictions so any field size can be processed seamlessly without boundary artifacts or out-of-memory errors.

### 6. How do FastAPI and Streamlit + PyDeck work together?
**FastAPI** (`src/api/main.py`) serves as the REST inference and benchmarking microservice (`/api/v1/forecast`, `/api/v1/benchmark`, `/api/v1/models`), while **Streamlit + PyDeck** (`app.py`) provides the interactive 3D WebGL geospatial user interface. The dashboard can call the FastAPI endpoint over HTTP or seamlessly fall back to running the exact same Python pipeline locally.

### 7. How is model performance measured (`IoU`, `Dice`, `Pixel Accuracy`)?
- **Pixel Accuracy** measures the overall percentage of correctly classified pixels, though it can be misleading when most of the field is healthy.
- **IoU (Intersection over Union / Jaccard)** measures `TP / (TP + FP + FN)` strictly on the infected disease class, penalizing both missed outbreaks and false alarms.
- **Dice (F1 Score)** measures `2 * TP / (2 * TP + FP + FN)`, providing a balanced harmonic mean of precision and recall for imbalanced disease masks.

### 8. Why is a 100% Pure-Python stack advantageous here?
Using **PyTorch, NumPy, Scikit-Learn, FastAPI, Streamlit, and PyDeck** eliminates separate Node.js/React build toolchains, cross-language serialization friction, and frontend/backend dependency drift. Data scientists and geospatial engineers can develop, test, containerize, and deploy the entire ML and 3D GIS stack in a single unified Python environment.
