# Polysora Rust Diagnosis

Detects common rust on corn leaves from images using hand-crafted features
(rust colour percentage, texture roughness, pustule density), a decision tree /
random forest built from scratch with the Max-Minority purity, and a
comparison with scikit-learn. Results: [ANALYSIS.md](ANALYSIS.md).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

The dataset is not stored in the repository. Download it from the
[`Dataset - v1` release](https://github.com/Ydiboras04/Polysora_Rust_Diagnosis/releases/tag/Dataset)
and unzip it at the project root:

```bash
gh release download Dataset
unzip dataset_v1.zip
```

Expected layout:

```
dataset/
├── malades/   # diseased leaves (label 1)
└── saines/    # healthy leaves (label 0)
```

## Usage

```bash
# Part 1 - feature extraction
python build_dataframe.py --max-per-class 400   # writes features.csv (800 leaves)

# Part 2 - Max-Minority best split of each feature
python max_minority.py

# Part 3 - train / compare the 4 models, save the deployed model
python train_models.py                          # writes results/ and models/model.pkl

# Part 4 - web app for field technicians
streamlit run app.py                            # http://localhost:8501

# Tests
python -m pytest
```

## Web app (Part 4)

`streamlit run app.py` opens a page with two tabs:

- **Diagnostic**: upload a leaf photo (`.png`, `.jpg`, `.jpeg`). The app shows
  the photo, extracts `pct_rouille`, `rugosite` and `densite_pustules` with the
  Part 1 functions, and loads `models/model.pkl` with `pickle.load` to predict.
  The result appears as a red alert "ATTENTION : Feuille Malade (Rouille
  détectée)" or a green "Feuille Saine" message. An expander shows the rust
  pixels that were detected.
- **Historique**: every analysed image is copied into `uploads/` (with
  `uploads/history.json`). A gallery built with `st.columns` shows the
  thumbnails with their diagnosis. The sidebar can empty it.

The sidebar slider sets the alert threshold on P(malade). Lowering it misses
fewer sick leaves, at the cost of more false alarms (see `ANALYSIS.md`).

| Diagnostic | Historique |
|---|---|
| ![](results/app_diagnostic.png) | ![](results/app_historique.png) |

## Project structure

| File | Role |
|---|---|
| `load_dataset.py` | lists / loads the images (resized to 256×256) |
| `features_extraction/` | `pct_rouille` (HSV), `rugosite` (Sobel), `densite_pustules` (personal feature) |
| `build_dataframe.py` | Part 1: builds `features.csv` |
| `max_minority.py` | Part 2: `purete` and `trouver_meilleur_split` |
| `scratch_models.py` | Part 3: `build_tree`, `MaxMinorityTree`, `MaxMinorityForest` |
| `train_models.py` | Part 3: comparison with scikit-learn, hyperparameters, importance |
| `ANALYSIS.md` | Part 3: results and answers to the questions |
| `models/model.pkl` | model used by the app (scikit-learn random forest) |
| `diagnosis.py` | Part 4: image → features → prediction, `uploads/` history |
| `app.py` | Part 4: Streamlit app |
| `tests/` | tests of the 4 parts (`python -m pytest`) |
