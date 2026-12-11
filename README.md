# Joint Classification of Emotional Tone and Hateful Content in Turkish Speech: A Comparison of Acoustic and Text-Based Models

> Code and data for the manuscript *"Joint Classification of Emotional Tone and Hateful Content in Turkish Speech: A Comparison of Acoustic and Text-Based Models"* (submitted to *PeerJ Computer Science*).
>
> 📖 **Detailed documentation** (notebook guides, feature and architecture specifications, troubleshooting) is in the [project wiki](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki).

## Title

**Joint Classification of Emotional Tone and Hateful Content in Turkish Speech: A Comparison of Acoustic and Text-Based Models**

## Description

This project classifies Turkish speech along two axes at the same time: the **tone** of the speaker (aggressive, neutral, happy) and the **content** of the sentence (hateful, neutral, positive). It compares classical acoustic models (RBF-SVM, Gaussian Naive Bayes, kNN), multi-task deep models (1D-CNN, BiGRU, BiLSTM) and text models (BERTurk, TF-IDF + linear SVM). All notebooks are stored with their outputs. → [Wiki – Description](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Description)

## Dataset Information

All data files are in the folder `joint-classification-tone-hateful-turkish/`.

| File | Content |
|---|---|
| `yuzYirmitext.xlsx` | 120 Turkish sentences, 40 per class; columns `text`, `label` (0 = neutral, 1 = hateful, 2 = positive), `kategori` (sentence index) |
| `sesler.rar` | 360 WAV recordings: 5 native Turkish speakers × 24 sentences × 3 tones; 40 recordings per content–tone combination |
| `labels.csv` | One row per recording: `name` (file name), `content`, `tone` (spelled `aggresive` in the file), `sentence_id` (speaker–sentence pair) |

- **Third-party sources:** hateful and neutral sentences from the Turkish Offensive Language Dataset (Tanyel et al., 2022; https://github.com/toygarr/lingda); positive sentences manually selected from public customer reviews on çiçeksepeti.com.
- **Speech data:** labels validated by three independent annotators; recorded with the informed consent of all volunteers; approved by the Çanakkale Onsekiz Mart University Ethics Committee for Science and Engineering Sciences (approval no. 2025-YÖNP-0007).

→ [Wiki – Dataset Information](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Dataset-Information)

## Code Information

| Notebook | Model | Input |
|---|---|---|
| `SVM/svm2.ipynb` | RBF-SVM (PCA + grid search) | 651-dim acoustic features |
| `Naive Bayes/complementNB1.ipynb` | Two-stage Gaussian Naive Bayes (file name is historical) | 422-dim acoustic features |
| `KNN/knn.ipynb` | kNN (k selected by 5-fold CV) | 18-dim prosodic vector |
| `CNN/`, `GRU/`, `LSTM/` → `*_deney1–5.ipynb` | Multi-task 1D-CNN, BiGRU, BiLSTM; five runs of identical code ("deney" = "experiment") | 250 × 128 log-Mel spectrogram + 18-dim prosodic vector |
| `TURKBERT.ipynb` | BERTurk (5-fold CV) and TF-IDF + linear SVM baseline | Sentence text |

→ [Wiki – Code Information](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Code-Information)

## Usage Instructions

1. Clone the repository and extract the recordings: `unrar x sesler.rar` (or 7-Zip / WinRAR) inside `joint-classification-tone-hateful-turkish/`.
2. In the first cell of each audio notebook set `CSV_PATH` (path to `labels.csv`) and `AUDIO_DIR` (folder with the WAV files). On Google Colab keep `drive.mount(...)` and use Drive paths; locally delete that line.
3. Run the notebooks top to bottom (Colab: *Runtime → Run all*). Use a GPU for the deep models and BERTurk.
4. In `TURKBERT.ipynb` load the text data with `pd.read_excel("yuzYirmitext.xlsx")`.

The train/test split is fixed (`random_state=42`); deep-model and BERTurk results vary slightly between runs. → [Wiki – Usage Instructions](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Usage-Instructions) · [Wiki – Troubleshooting](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Troubleshooting)

## Requirements

Python ≥ 3.10 (experiments: Python 3.12 on Google Colab). Install the libraries with:

```bash
pip install -r requirements.txt
```

Main libraries: numpy, pandas 2.2.2, scikit-learn 1.6.1, imbalanced-learn, librosa (≥ 0.10, < 1.0), tensorflow, torch 2.9.0, transformers, emoji 2.15.0, openpyxl, matplotlib, seaborn, joblib. On Colab only `!pip install -q emoji` is needed. → [Wiki – Requirements](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Requirements)

## Methodology

- **Split:** 288 training / 72 test recordings, `GroupShuffleSplit(test_size=0.2, random_state=42)` grouped by `sentence_id`; identical in all audio notebooks.
- **Augmentation (deep models only):** each training recording + 5 noisy + 5 pitch-shifted copies (3,168 samples); test recordings are never augmented.
- **Deep models:** spectrogram encoder (1D-CNN or 3-layer BiGRU/BiLSTM) + prosodic branch, shared dense layers, two softmax heads (loss weights tone 0.1, content 0.9); Adam, up to 200 epochs, early stopping and learning-rate reduction; five runs each.
- **Text models:** BERTurk (`savasy/bert-base-turkish-sentiment-cased`, lr 2 × 10⁻⁵, batch 8, 3 epochs) and TF-IDF + linear SVM, both with 5-fold cross-validation.

### Results

| Audio model (72 test recordings) | Tone acc. (%) | Content acc. (%) |
|---|---|---|
| RBF-SVM | 88.89 | 61.11 |
| Gaussian Naive Bayes | 83.33 | 55.56 |
| kNN | 79.17 | 58.33 |
| 1D-CNN | 75.00 ± 7.54 | 63.33 ± 5.25 |
| BiGRU | 75.28 ± 11.60 | 55.83 ± 2.48 |
| BiLSTM | 66.11 ± 10.79 | 54.17 ± 3.26 |

*Note:* 1D-CNN, BiGRU and BiLSTM values are the **mean ± SD over five independent runs** (`*_deney1–5`); the classical models come from a single run.

| Text model (120 sentences, 5-fold CV) | Accuracy (%) | Macro F1 |
|---|---|---|
| BERTurk | 78.3 ± 6.1 | 0.766 ± 0.077 |
| TF-IDF + linear SVM | 60.0 | 0.578 |

*Note:* BERTurk values are the **mean ± SD over the five folds**.

**Limitations:** small read-speech dataset (5 speakers); for the deep models the test partition also served as the monitoring set for early stopping and learning-rate scheduling, so their accuracies may be slightly optimistic. The split groups recordings by speaker–sentence pair, so the same sentence text read by another speaker can occur in both partitions.

→ [Wiki – Methodology](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Methodology)

## Citations

If you use this code or data, please cite:

> Avcı, E., Kaplan, S. B., Strazimiri, T., Karasulu, B., Dinç Aydemir, S., & Borandağ, E. Joint Classification of Emotional Tone and Hateful Content in Turkish Speech: A Comparison of Acoustic and Text-Based Models. Manuscript submitted to *PeerJ Computer Science*.

Third-party data and model:

1. Tanyel, T., Alkurdi, B., & Ayvaz, S. (2022). Linguistic-based data augmentation approach for offensive language detection. *UBMK 2022*, 1–6. https://doi.org/10.1109/UBMK55850.2022.9919562
2. Schweter, S. (2020). BERTurk – BERT models for Turkish. *Zenodo*. https://doi.org/10.5281/zenodo.3770924

→ [Wiki – Citations](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Citations)

## License & Contribution Guidelines

- **Code:** MIT License (see [LICENSE](LICENSE)).
- **Speech data:** non-commercial research use only; must not be used to identify the speakers. Third-party sentences remain subject to the terms of their sources.
- **Contributions:** open an issue for bugs or questions; discuss larger changes in an issue before submitting a pull request.
- **Authors:** Elif Avcı, Simge Buse Kaplan, Tesnim Strazimiri, Bahadır Karasulu, Sibel Dinç Aydemir, Emin Borandağ (corresponding author: emin.borandag@cbu.edu.tr).

→ [Wiki – License & Contribution Guidelines](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/License-and-Contribution-Guidelines)
