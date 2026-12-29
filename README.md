<a name="top"></a>

<div align="center">

# Cross-Lingual Voice Deepfake Detection

### Detecting AI-generated voice clones across unseen languages with Vision Transformers

*Language change can hide the words. It cannot always hide the generation artifacts.*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ViT](https://img.shields.io/badge/Model-vit--base--patch16--224-2563eb?style=flat)](https://huggingface.co/google/vit-base-patch16-224)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit%20App-FF4B4B?style=flat&logo=streamlit&logoColor=white)](#live-demo)

[![Zero-shot TNR](https://img.shields.io/badge/Zero--shot_TNR-98.45%25-00A878?style=for-the-badge&labelColor=101820)](#results)
[![Real audio FPR](https://img.shields.io/badge/Real_audio_FPR-1.55%25-1668C3?style=for-the-badge&labelColor=101820)](#results)
[![Russian test set](https://img.shields.io/badge/Zero--shot_test-Russian-7C3AED?style=for-the-badge&labelColor=101820)](#datasets)

**[Results](#results) · [Pipeline](#pipeline) · [Datasets](#datasets) · [Live demo](#live-demo) · [Setup](#setup)**

</div>

---

## Why This Matters

AI voice cloning now powers large-scale fraud and identity spoofing. A detector trained on one language can learn **language-dependent shortcuts**—phonetics, pronunciation, and recording habits—instead of the **universal spectral artifacts** left by vocoders and neural codecs.

> **Research question:** Can an English-trained model detect synthetic speech in a language it has never heard?

## The Idea

Convert every utterance into a **mel-spectrogram image** and classify it with a **Vision Transformer** (`vit-base-patch16-224`, 2-class head). Spectral generation artifacts can persist across languages, so the model can learn the evidence that matters without target-language training data.

<div align="center">

<img src="spectrogram_transformation.png" alt="Raw waveform to mel-spectrogram transformation" width="85%">

<sub><b>From speech to signal:</b> the waveform becomes a time-frequency image that the ViT can inspect.</sub>

</div>

## At a Glance

| Area | What the project does |
|:---|:---|
| **Input** | WAV or FLAC speech, converted to 16 kHz mono |
| **Representation** | 4-second clip → 128-bin mel spectrogram → 224 × 224 RGB image |
| **Model** | `vit-base-patch16-224` with a 2-class classification head |
| **Output** | REAL or FAKE verdict with a confidence score |
| **Evaluation** | English training, zero-shot Russian testing |
| **Application** | Streamlit app for interactive clip analysis |

## Pipeline

<a name="pipeline"></a>

```text
WAV / FLAC audio
       |
       v
16 kHz mono + silence trimming + 4-second window
       |
       v
128-bin mel spectrogram
       |
       v
Normalize -> resize to 224 x 224 -> repeat to RGB
       |
       v
Vision Transformer (ViT-B16/224)
       |
       v
REAL / FAKE + confidence score
```

The inference path is implemented in [`inference.py`](inference.py), and the interactive experience is implemented in [`app.py`](app.py).

## Results

<a name="results"></a>

### Zero-shot cross-lingual evaluation

English-trained models were evaluated on unseen Russian speech. The proposed ViT substantially outperforms the ResNet-18 baseline on both reported real-audio metrics.

| Metric | ViT (proposed) | ResNet-18 (baseline) |
|:---|---:|---:|
| **True Negative Rate** — real audio correctly identified | **98.45%** | ~65% |
| **False Positive Rate** — real audio falsely flagged as AI | **1.55%** | ~35% |

<div align="center">

<img src="zero_shot_results.png" alt="Zero-shot cross-lingual evaluation on Russian" width="45%">
<img src="vit_vs_resnet_comparison.png" alt="ViT vs ResNet-18 zero-shot performance" width="49%">

<sub><b>Left:</b> zero-shot evaluation on Russian. <b>Right:</b> ViT versus ResNet-18.</sub>

</div>

<details>
<summary><b>Open the complete result figures</b></summary>

<br>

<div align="center">

<img src="fig2_zero_shot.png" alt="Zero-shot results" width="48%">
<img src="fig3_russian_generalization.png" alt="Russian generalization" width="48%">

<sub>Zero-shot results and Russian generalization.</sub>

</div>

<div align="center">

<img src="fig4_melspectrograms.png" alt="Mel-spectrogram examples" width="80%">

<sub>Mel-spectrogram examples used for model analysis.</sub>

</div>

</details>

## Datasets

<a name="datasets"></a>

| Dataset | Language | Samples | Role |
|:---|:---|---:|:---|
| **ASVspoof 2019 LA** | English | 50,224 | Training |
| **ADD 2022** | Mandarin | 55,408 | Generalization reference |
| **M-AILABS (ru_RU)** | Russian | 20,499 | Zero-shot test |

<div align="center">

<img src="fig1_dataset_balance.png" alt="Dataset class balance" width="48%">
<img src="dataset_distribution.png" alt="Dataset distribution" width="48%">

<sub>Class balance and dataset distribution across the project data.</sub>

</div>

## Live Demo

<a name="live-demo"></a>

[![Streamlit App](https://img.shields.io/badge/Streamlit-Open_the_demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](#live-demo)

Run the Streamlit app, drag and drop a WAV or FLAC clip, and inspect:

- **Waveform and mel-spectrogram** views of the uploaded speech.
- **REAL or FAKE verdict** from the trained Vision Transformer.
- **Confidence score** for the selected prediction.

```bash
streamlit run app.py
```

The app expects the final checkpoint at `saved_models/best_vit_deepfake_model.pth`.

## Repository Structure

<details>
<summary><b>Browse the notebooks, inference code, and figures</b></summary>

<br>

| Path | Purpose |
|:---|:---|
| `Implementation 1.ipynb` | Data pipeline + ViT training (English → mel-spectrograms) |
| `impl copy.ipynb` | Extended training notebook incl. evaluation metrics (precision/recall/F1) |
| `final graphs.ipynb` | All result figures (dataset balance, zero-shot, ViT vs ResNet, spectrograms) |
| `review 2 graphs.ipynb` | Review-presentation figures |
| `inference.py` | Reusable inference pipeline (16 kHz, 4 s clips, 128-mel → 224 × 224 → ViT) |
| `app.py` | Streamlit demo app |
| `fig*.png`, `*.png` | Result figures |

</details>

## Setup

<a name="setup"></a>

### 1. Install dependencies

```bash
pip install torch torchaudio torchvision transformers \
            streamlit librosa matplotlib seaborn pandas scikit-learn tqdm
```

### 2. Reproduce the experiments

Run the notebooks in this order:

```text
Implementation 1.ipynb
        ↓
impl copy.ipynb
        ↓
final graphs.ipynb
```

### 3. Use the detector

Place `best_vit_deepfake_model.pth` in `saved_models/`, then launch:

```bash
streamlit run app.py
```

<details>
<summary><b>Model weights: expected files and sizes</b></summary>

<br>

Trained checkpoints (~1 GB total) are **excluded from this repository** because they exceed GitHub size limits.

| File | Size | Description |
|:---|---:|:---|
| `best_vit_deepfake_model.pth` | 327 MB | **Final ViT detector** — loaded by `inference.py` by default |
| `best_cross_lingual_vit.pth` | 327 MB | Cross-lingual training checkpoint |
| `best_augmented_cross_lingual_vit.pth` | 327 MB | Augmentation-trained variant |
| `best_resnet_baseline.pth` | 43 MB | ResNet-18 baseline for comparison |

To reproduce the results, run the training notebooks. To use the demo app, place `best_vit_deepfake_model.pth` in `saved_models/`.

</details>

<details>
<summary><b>Dataset metadata CSVs</b></summary>

<br>

`train_metadata.csv`, `val_metadata.csv`, `cross_lingual_train.csv`, `cross_lingual_val.csv`, and `russian_test.csv` are generated by the preprocessing cells in the notebooks and excluded via `.gitignore`.

</details>

## Research Notes

- Academic work for **MCA Dissertation-2, VIT**.
- Research and educational use only — **not a production forensic tool**.
- Russian TTS source: [M-AILABS](https://github.com/i-celeste-aurora/m-ailabs-dataset).
- No license is specified; all rights reserved by the author unless otherwise stated.

<div align="center">

---

**Cross-Lingual Voice Deepfake Detection**<br>
*Exploring language-independent forgery evidence with Vision Transformers.*

[Back to top](#top)

</div>
