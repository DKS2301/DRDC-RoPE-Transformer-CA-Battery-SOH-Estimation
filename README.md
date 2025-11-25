# DRDC-RoPE Transformer-CA — for Battery SOH Estimation

An implementation of a hybrid deep model for battery **State of Health (SOH)** estimation that combines:

* **DRDC** — Dilated Residual Denoising Convolution (denoise + multi-scale temporal features)
* **RoPE Transformer** — Transformer encoder with *rotary position embeddings* for better temporal inductive bias
* **Channel Attention (CA)** — feature re-weighting across channels to highlight important health indicators

This repo includes data loading & preprocessing, a 12-feature extraction pipeline, dataset creation, model components, training with a cosine-warmup-restarts LR scheduler, evaluation, visualization utilities, Leave-One-Out CV and model comparison utilities — everything you need to reproduce, analyze, and extend the method.

---

## Table of contents

* [Why this approach](#why-this-approach)
* [Project structure](#project-structure)
* [Quick start (Colab)](#quick-start-colab)
* [Installation](#installation)
* [Data](#data)
* [Feature extraction](#feature-extraction)
* [Model components](#model-components)
* [Training & scheduler](#training--scheduler)
* [Evaluation & visualization](#evaluation--visualization)
* [Usage examples](#usage-examples)
* [Tips, diagnostics & best practices](#tips-diagnostics--best-practices)
* [Extending the pipeline](#extending-the-pipeline)
* [References](#references)
* [License](#license)

---

## Why this approach

**Purpose**: denoise raw charge/discharge signals (DRDC), highlight the most informative health channels (CA), then model long- and mid-range temporal dependencies (RoPE Transformer) to predict SOH robustly across different batteries and measurement noise levels.

**Effect**:

* DRDC reduces measurement noise and preserves multi-scale features.
* Channel Attention amplifies features that correlate with SOH.
* RoPE Transformer retains relative positional info and improves generalization for long sequences compared to absolute positional encodings.
* Cosine annealing + warmup restarts improves convergence stability and escapes local minima.

---

## Project structure

```
├── notebook.ipynb            # Colab-friendly cells (main pipeline)
├── model.py                  # Model classes (ChannelAttention, DRDC, RoPE Transformer, full model)
├── data_loader.py            # BatteryDataLoader & FeatureExtractor
├── train_utils.py            # Trainer, scheduler, evaluation, plotting utilities
├── saved_models/             # Best models saved during training
├── outputs/                  # Figures and CSV outputs
└── README.md                 # This file
```

> In the Colab snippet you provided these are inline cells — split them to the files above if you want modularity.

---

## Quick start (Colab)

1. Open a new Google Colab notebook.
2. Paste the code cells you already have (installation → data loader → feature extractor → model → training → main).
3. Run the first cell to install packages:

```bash
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

4. Run the cells in order. Replace synthetic demo data with real NASA / CALCE files where indicated.

---

## Installation (local / Colab)

```bash
# Colab (GPU runtime recommended)
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install pandas numpy scikit-learn matplotlib seaborn scipy

# For a local environment (modify CUDA wheel / PyTorch version as needed)
pip install torch torchvision torchaudio
pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

---

## Data

Supported:

* **NASA PCoE battery datasets** (.mat files) — `load_nasa_battery()` handles the nested structure and extracts cycle-level signals.
* **CALCE datasets** (Excel) — `load_calce_battery()` reads tabular measurements.

**Note**: NASA downloads are often manual — the notebook includes wget/unzip placeholders and also synthetic data generation so you can develop without waiting for access.

---

## Feature extraction

We extract **12 hand-crafted health features (HF1–HF12)** derived from charge/discharge signals and incremental capacity (IC) analysis:

* **Charging features (HF1–HF6)**: CC time, CV time, CC current integral, charge time ratio, average charge voltage/current.
* **Discharge features (HF7–HF9)**: equal voltage drop time (3.5→2.8V), average discharge voltage, average discharge current.
* **IC features (HF10–HF12)**: main dQ/dV peak height, peak position, peak area (smoothed with Savitzky–Golay).

These are computed per cycle and returned as a `DataFrame` plus an SOH array.

**Why these features?** They capture electrochemical signatures (voltage plateau shifts, capacity fade, charge dynamics) that correlate with SOH and are robust across different testers.

---

## Model components (high-level)

1. **ChannelAttention** — squeezes sequence over time (GAP + GMP) and recalibrates feature channels.
2. **DRDC (DilatedResidualBlock & DRDC module)** — dual branch (dilated conv + standard conv) residual blocks to capture multi-scale temporal contexts and estimate/produce a denoised signal (X − noise).
3. **RoPE Transformer**

   * Rotary Position Embeddings applied per-head for better relative-position modeling.
   * Multi-head self-attention → feed-forward layers with LayerNorm and residuals.
4. **Regression head** — project final Transformer output (last timestep) to a SOH scalar.

**Data shape**: `(batch, seq_len, features=12)` — model returns a scalar SOH (normalized during training).

---

## Training & scheduler

* Loss: **MSELoss** (regression)
* Optimizer: **AdamW**
* Scheduler: **CosineAnnealingWarmupRestarts** — warmup + cosine decay with restarts; helps with plateau & escaping local minima
* Regularization: gradient clipping, weight decay, dropout
* Early stopping with patience (configurable)

**Training loop features**:

* Per-epoch train/val loss tracking
* Save best model (`best_model.pth`)
* Periodic verbose logging

---

## Evaluation & visualization

* Metrics: **MAE**, **RMSE**, **R²**
* Plotting utilities:

  * Prediction vs Actual SOH (with metrics annotated)
  * Error time series
  * Training history (log scale option)
  * Feature correlation (Pearson) bar + heatmap
* Leave-One-Out CV and model comparison functions are included for robust evaluation across batteries.

---

## Usage examples

### Run main pipeline (demo)

```python
# in notebook's final cell
if __name__ == "__main__":
    model, predictions, actuals, mae, rmse, r2 = main()
```

### Leave-One-Out CV

```python
batteries_data = {
    'B0005': (features_df_b0005, soh_b0005),
    'B0006': (features_df_b0006, soh_b0006),
    ...
}
results = leave_one_out_cv(batteries_data, config)
```

### Compare with other architectures

```python
results = compare_models(features_df, soh, config)
```

---

## Tips, diagnostics & best practices

* **Scale features per battery group** (train scaler on training batteries, apply to test) to avoid data leakage.
* **Sequence length**: 20 is a good start; increase if the battery shows long-term slow trends — but watch memory/GPU.
* **Batch size**: depends on GPU memory. Use gradient accumulation if batches are too small.
* **Inspect attention maps** (optional): helps interpret which time steps the Transformer focuses on.
* **Diagnose overfitting**:

  * Training loss decreases, val loss increases → add dropout / weight decay, reduce model size, augment data.
  * Training and val oscillate → lower learning rate or increase warmup steps.
* **DRDC behavior**: check reconstructed noise magnitude; if denoising is too aggressive it may remove important signal — reduce decoder strength or adjust residual weighting.
* **Reproducibility**: set seeds (already in `set_seed()`), use deterministic cudnn flags (present), but performance may be slightly affected.

---

## Common pitfalls

* Feeding raw, unaligned cycles: ensure charge/discharge pairs are aligned before IC analysis.
* Using global scaler across batteries (can leak future info) — fit scaler only on training set.
* Too-large `num_heads` vs `embed_dim` mismatch — ensure `embed_dim % num_heads == 0`.

---

## Hyperparameter suggestions (starting grid)

* `sequence_length`: 10 — 40
* `embed_dim`: 64 — 128
* `num_heads`: 4 — 8
* `cnn_channels`: 128 — 512
* `dilation_rates`: [1,2,4,8] or [1,2,4,8,16]
* `learning_rate`: 1e-4 — 5e-4
* `batch_size`: 32 — 256 (GPU dependent)

---

## Extending the pipeline

* Add **attention visualization** to interpret per-feature importance over time.
* Add **RUL estimation** head that maps SOH → RUL or directly regresses remaining cycles.
* Replace the hand-crafted features with learned features from raw voltage/current traces (1D CNN front-end).
* Add **uncertainty quantification** (e.g., MC Dropout, deep ensembles) for reliable deployment.

---

## References

* NASA PCoE Battery Datasets — prognostics data repository (PCoE).
* Suited literature: works on Transformer variants for time series, rotary position embeddings (RoPE), dilated convolutions & residual blocks for sequential data.

(Include the exact Jia et al. or DRDC-RoPE paper citation here if you have it.)

---

## License

This repository is provided for research and education. Please include an appropriate open-source license header (e.g., MIT) if you plan to publish or share.

---
