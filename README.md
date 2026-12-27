# Kepler Exoplanet Finder

A dark-mode observatory web application (Python 3.9+ compatible) built with Streamlit, Plotly, and PyTorch for inspecting Kepler light curves, classifying transit candidates with a dual-view 1D CNN (`ExoplanetDualCNN`), comparing targets side-by-side, and asking grounded astrophysics questions via **Astro AI Copilot**.

## Architecture

- **`src/model.py`** — `ExoplanetDualCNN`: dual-branch 1D CNN taking a `201`-bin global folded phase view `(B, 1, 201)` and a `61`-bin local transit-zoomed view `(B, 1, 61)` to output transit classification logits.
- **`src/train.py`** — Training pipeline supporting `--mode synthetic_bootstrap` (baseline checkpoint using real KOI periods/durations + cached stars + synthetic U/V-shaped curves) and `--mode cached` (trains on real Kepler light curves in `data/dataset.npz` or `data/star_cache/`), saving `models/best_model.pt` and `models/metrics.json`.
- **`src/phase_folding.py`** — Phase-folding, `201`-bin global & `61`-bin local view generation, CSV parsing, `.npz` cache loading, and demo target builders.
- **`src/inference.py`** — Checkpoint loader (`models/best_model.pt`), validation metrics loader (`models/metrics.json`), threshold calibration, and graceful heuristic fallback.
- **`src/astro_assistant.py`** — `answer_astro_question(question, star_context)` wired to `GEMINI_API_KEY` / `GOOGLE_API_KEY` or `OPENAI_API_KEY` via environment variables, with a grounded offline responder fallback.
- **`src/reporting.py`** — JSON and Markdown report exporters.
- **`app.py`** — Thin Streamlit UI with deep-space observatory theme (`#0B0F19` / `#131A2B`, cyan & amber accents), Transit Inspector, Compare Mode, Threshold Slider, and Astro AI Copilot.

## Setup & Run Instructions (Python 3.9+)

1. Activate your `.venv` (or create one) and install dependencies:
   ```bash
   python3 -m pip install -r requirements.txt
   ```

2. Train or refresh the baseline model checkpoint (already generated in `models/best_model.pt` & `models/metrics.json`):
   ```bash
   python3 -m src.train --mode synthetic_bootstrap
   ```

3. (Optional) Configure an LLM API key for live Astro AI Copilot answers:
   ```bash
   export GEMINI_API_KEY="your-key-here"
   # or: export OPENAI_API_KEY="your-key-here"
   ```
   If no API key is set, Astro AI Copilot automatically uses its grounded offline astrophysics responder.

4. Launch the web application:
   ```bash
   streamlit run app.py
   ```

## Expanding `data/star_cache/` & Retraining on Real Kepler Data

To avoid downloading all 400 stars from MAST at once, you can cache stars in small batches using `build_dataset`:

```bash
python3 -c "from src.build_dataset import build_dataset; build_dataset(limit=25)"
python3 -m src.train --mode cached
```

> **Note on Bootstrap vs. Full-Catalog Training:** `models/best_model.pt` generated via `--mode synthetic_bootstrap` is a baseline demonstration checkpoint trained on synthetic U-shaped planetary transits vs. V-shaped/secondary-eclipse/noise false positives (plus any cached stars in `data/star_cache/`). For scientific evaluation on real Kepler Objects of Interest, expand `data/star_cache/` and retrain with `--mode cached`.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
