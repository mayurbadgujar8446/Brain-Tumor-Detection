# NeuroScan AI — Brain Tumor Detection

A Flask web application that classifies brain MRI scans into 4 categories (**Glioma**, **Meningioma**, **No Tumor**, and **Pituitary Tumor**) with:

- **Temperature-scaled confidence calibration** and Shannon entropy-based inconclusive detection
- **Grad-CAM visual explanations** showing peak neural activation regions on the MRI
- **Downloadable clinical PDF reports** generated with ReportLab
- **Pure NumPy + `h5py` inference backend** (with optional TensorFlow fallback) that runs fast on CPU and deploys cleanly to Vercel without heavy ML runtime bundles

## Project Structure

- `main.py` — Flask server, prediction/calibration logic, report routes, and Vercel serverless support
- `numpy_model.py` — Pure NumPy + `h5py` VGG16 inference and analytical Grad-CAM implementation
- `gradcam.py` — Grad-CAM overlay generator (supports both TensorFlow and NumPy backends)
- `report_generator.py` — Clinical PDF report generator (ReportLab)
- `index.html` — Responsive web UI with Original / Heatmap / Compare viewer
- `brain_tumour_detect.ipynb` — Training notebook
- `Te-*.jpg` — 4 sample MRI scans (one per class) for quick testing

## Large Assets (Not Stored in Git)

1. **Dataset (`archive/`)**: Excluded from Git (7,200 images, ~160 MB). Use the 4 included sample scans (`Te-gl_0015.jpg`, `Te-meTr_0001.jpg`, `Te-noTr_0004.jpg`, `Te-piTr_0003.jpg`) to test immediately, or place your own `archive/Training` and `archive/Testing` folders locally for retraining.
2. **Trained Model (`model.h5`, ~122 MB)**: Exceeds GitHub's 100 MB per-file limit, so it is excluded from Git. On Vercel, it is served via **Vercel Blob** using the `MODEL_URL` environment variable and cached in `/tmp/model.h5`. Locally, place `model.h5` in the project root (or set `MODEL_URL`).

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
$env:FORCE_NUMPY_BACKEND='1'
.\.venv\Scripts\python.exe main.py
```

Open `http://127.0.0.1:5000`.

> Optional: If TensorFlow is supported on your system, install `tensorflow>=2.15.0` and run without `FORCE_NUMPY_BACKEND` to use TensorFlow instead of the NumPy/`h5py` backend.

## Environment Variables

| Variable | Purpose |
|---|---|
| `FORCE_NUMPY_BACKEND` | Set to `1` to use the lightweight NumPy/`h5py` backend directly |
| `MODEL_URL` | Public HTTPS URL to download `model.h5` when not present locally (used on Vercel) |
| `VERCEL` | Automatically set on Vercel; switches temp storage to `/tmp/uploads` and `/tmp/matplotlib` |
