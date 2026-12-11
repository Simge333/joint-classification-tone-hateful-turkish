# Joint Classification of Emotional Tone and Hateful Content in Turkish Speech

> Code and data for the manuscript *"Joint Classification of Emotional Tone and Hateful Content in Turkish Speech: A Comparison of Acoustic and Text-Based Models"* (submitted to *PeerJ Computer Science*).

**Contents:**
[Title](#title) ·
[Description](#description) ·
[Dataset Information](#dataset-information) ·
[Code Information](#code-information) ·
[Usage Instructions](#usage-instructions) ·
[Requirements](#requirements) ·
[Methodology](#methodology) ·
[Citations](#citations) ·
[License & Contribution Guidelines](#license--contribution-guidelines)

**Detailed documentation:** each section below is also available as a separate page in the [project wiki](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki).

---

## Title

**Joint Classification of Emotional Tone and Hateful Content in Turkish Speech: A Comparison of Acoustic and Text-Based Models**

Repository: https://github.com/Simge333/joint-classification-tone-hateful-turkish

---

## Description

> 📖 Details: [Wiki – Description](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Description)

Hate speech detection is usually treated as a text classification problem. In speech, however, *how* something is said (tone, prosody) carries as much information as *what* is said. This project classifies Turkish speech along two axes at the same time:

| Task | Classes |
|---|---|
| Tone of the speaker | aggressive, neutral, happy |
| Content of the sentence | hateful, neutral, positive |

The repository contains:

- **Audio code:** three classical machine learning baselines (RBF-SVM, Gaussian Naive Bayes, k-nearest neighbors) and three multi-task deep learning models (1D-CNN, BiGRU, BiLSTM) that predict tone and content jointly from Turkish speech recordings.
- **Text code:** a fine-tuned BERTurk model and a TF-IDF + linear SVM baseline for three-class content classification of the same sentences.
- **Data:** a 120-sentence Turkish text dataset, 360 newly recorded Turkish speech files and their label file.

All notebooks are stored **with their outputs**, so the reported results, classification reports and figures can be inspected without re-running them.

---

## Dataset Information

> 📖 Details: [Wiki – Dataset Information](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Dataset-Information)

The study uses two third-party text sources and one newly collected speech dataset. All data files are in the folder `joint-classification-tone-hateful-turkish/`.

| File | Content | Size |
|---|---|---|
| `yuzYirmitext.xlsx` | Text dataset ("yüz yirmi" = "one hundred twenty") | 120 sentences |
| `sesler.rar` | Speech recordings in WAV format ("sesler" = "recordings") | 360 files |
| `labels.csv` | Tone and content labels of the speech recordings | 360 rows |

### 1. Turkish Offensive Language Dataset (third-party source)

| Item | Information |
|---|---|
| Original publication | Tanyel, T., Alkurdi, B., & Ayvaz, S. (2022). Linguistic-based data augmentation approach for offensive language detection. *7th International Conference on Computer Science and Engineering (UBMK)*, 1–6. |
| DOI | https://doi.org/10.1109/UBMK55850.2022.9919562 |
| Data repository | https://github.com/toygarr/lingda |
| Use in this study | Hateful and neutral sentences were selected from this corpus and re-annotated into the target categories. |

### 2. Çiçeksepeti.com customer reviews (third-party source)

| Item | Information |
|---|---|
| Source | Customer reviews on the Turkish e-commerce platform çiçeksepeti.com (https://www.ciceksepeti.com) |
| Collection method | Positive customer reviews were manually selected from publicly accessible product review pages. |
| Use in this study | Positive sentences that balance the three content classes, because the offensive language corpus contains few positive expressions. |

### 3. Text dataset: `yuzYirmitext.xlsx`

120 Turkish sentences, 40 per class (hateful, neutral, positive).

| Column | Type | Description |
|---|---|---|
| `text` | string | Turkish sentence |
| `label` | integer | `0` = neutral, `1` = hateful, `2` = positive |
| `kategori` | integer | Sentence index (1–120) |

### 4. Newly collected speech dataset: `sesler.rar` and `labels.csv`

| Item | Information |
|---|---|
| Speakers | 5 adult volunteers, native speakers of Turkish |
| Sentences | 24 per speaker (8 hateful, 8 neutral, 8 positive), taken from the text dataset |
| Tones | Each sentence read in 3 tones: aggressive, neutral, happy |
| Total recordings | 360 WAV files (5 speakers × 24 sentences × 3 tones) |
| Class balance | 40 recordings for each of the 9 content–tone combinations |
| Processing | Loaded as mono audio and resampled to 22,050 Hz with librosa |
| Annotation | Tone and content labels validated by three independent annotators |
| Ethics approval | Çanakkale Onsekiz Mart University, Ethics Committee for Science and Engineering Sciences, approval number 2025-YÖNP-0007 |
| Consent | Recordings were collected with the informed consent of all volunteers |

Columns of `labels.csv` (one row per recording):

| Column | Type | Description |
|---|---|---|
| `name` | string | WAV file name inside `sesler.rar` |
| `content` | string | Content label: `hateful`, `neutral`, `positive` |
| `tone` | string | Tone label: `aggresive`, `neutral`, `happy` (the spelling `aggresive` is used in the file) |
| `sentence_id` | integer | Identifier of a speaker–sentence pair; its three tonal renditions share the same ID and are always placed in the same train/test partition |

### How to load the data

```python
import pandas as pd
import librosa

labels = pd.read_csv("labels.csv")             # 360 rows: name, content, tone, sentence_id
text   = pd.read_excel("yuzYirmitext.xlsx")    # 120 rows: text, label, kategori

row = labels.iloc[0]
signal, sr = librosa.load(f"sesler/{row['name']}", sr=22050, mono=True)
print(row["content"], row["tone"], signal.shape, sr)
```

---

## Code Information

> 📖 Details: [Wiki – Code Information](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Code-Information)

### Repository structure

```text
joint-classification-tone-hateful-turkish/
├── README.md
├── LICENSE
└── joint-classification-tone-hateful-turkish/
    ├── labels.csv
    ├── sesler.rar
    ├── yuzYirmitext.xlsx
    ├── SVM/svm2.ipynb
    ├── Naive Bayes/complementNB1.ipynb
    ├── KNN/knn.ipynb
    ├── CNN/CNN_deney1.ipynb … CNN_deney5.ipynb      ("deney" = "experiment")
    ├── GRU/GRU_deney1.ipynb … GRU_deney5.ipynb
    ├── LSTM/LSTM_deney1.ipynb … LSTM_deney5.ipynb
    └── TURKBERT.ipynb
```

### Notebooks

| Notebook | Model | Input | Output |
|---|---|---|---|
| `SVM/svm2.ipynb` | RBF-SVM with standardization, PCA (98% variance) and grid search over C ∈ {100, 300, 500}, γ ∈ {10⁻⁴, 10⁻³} | 651-dim handcrafted acoustic features | Tone and content classification reports, confusion matrices, ROC curves |
| `Naive Bayes/complementNB1.ipynb` | Two-stage Gaussian Naive Bayes (tone model, then content model using out-of-fold tone probabilities) with PCA, SMOTE/ADASYN oversampling and isotonic calibration | 422-dim acoustic features (425-dim for content) | Tone and content classification reports, confusion matrices |
| `KNN/knn.ipynb` | kNN, k ∈ {3, 5, 7, 9, 11} selected by 5-fold cross-validation | 18-dim prosodic vector | Tone and content classification reports, confusion matrices |
| `CNN/CNN_deney1–5.ipynb` | Multi-task 1D-CNN, five independent runs of identical code | Log-Mel spectrogram (250 × 128) + 18-dim prosodic vector | Tone and content results of each run |
| `GRU/GRU_deney1–5.ipynb` | Multi-task BiGRU, five runs | Same as CNN | Same as CNN |
| `LSTM/LSTM_deney1–5.ipynb` | Multi-task BiLSTM, five runs | Same as CNN | Same as CNN |
| `TURKBERT.ipynb` | BERTurk (`savasy/bert-base-turkish-sentiment-cased`) with stratified 5-fold cross-validation; TF-IDF + linear SVM baseline | Sentence text | Per-fold and mean accuracy and macro F1, averaged 5-fold confusion matrix |

The file name `complementNB1.ipynb` is historical; the model it contains is Gaussian Naive Bayes.

---

## Usage Instructions

> 📖 Details: [Wiki – Usage Instructions](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Usage-Instructions)

### Step 1: Download the repository and extract the recordings

```bash
git clone https://github.com/Simge333/joint-classification-tone-hateful-turkish.git
cd joint-classification-tone-hateful-turkish/joint-classification-tone-hateful-turkish
unrar x sesler.rar        # or use 7-Zip / WinRAR; this creates the folder sesler/
```

### Step 2: Set the data paths

Each audio notebook defines two paths in its first code cell. Set them to the location of the data:

```python
CSV_PATH  = "labels.csv"   # path to labels.csv
AUDIO_DIR = "sesler"       # folder with the extracted WAV files
```

- **Google Colab:** upload the inner `joint-classification-tone-hateful-turkish/` folder (including the extracted `sesler/` folder) to Google Drive, keep the line `drive.mount('/content/drive')` and set the paths, for example `CSV_PATH = "/content/drive/MyDrive/joint-classification-tone-hateful-turkish/labels.csv"`.
- **Local computer:** delete the `drive.mount(...)` line and use the relative paths shown above.

### Step 3: Run the audio models

| Models | Notebooks to run | Result |
|---|---|---|
| Classical baselines | `SVM/svm2.ipynb`, `Naive Bayes/complementNB1.ipynb`, `KNN/knn.ipynb` | Tone and content results on the 72 test recordings |
| Deep learning models | `CNN_deney1` to `CNN_deney5`, `GRU_deney1` to `GRU_deney5`, `LSTM_deney1` to `LSTM_deney5` | Tone and content results of one run per notebook; the mean ± SD over the five runs is reported in the paper |

Run every notebook from top to bottom (in Colab: *Runtime → Run all*).

### Step 4: Run the text models

1. Open `TURKBERT.ipynb` and select a GPU runtime.
2. In the data-loading cell, load the text dataset with `df = pd.read_excel("yuzYirmitext.xlsx")`.
3. Run all cells. The notebook prints the accuracy and macro F1 of each fold, their mean ± SD, the averaged 5-fold confusion matrix and the TF-IDF + linear SVM baseline results.

### Notes on reproducibility

- The train/test split is fixed (`GroupShuffleSplit`, `random_state=42`) and identical in all audio notebooks.
- Data augmentation, weight initialization and mini-batch order are random, so each deep-learning run gives slightly different results; for this reason every architecture was run five times.
- BERTurk fine-tuning on a GPU is not fully deterministic, so a re-run can change the fold accuracies slightly.

---

## Requirements

> 📖 Details: [Wiki – Requirements](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Requirements)

- Python ≥ 3.10 (the experiments were run with Python 3.12 on Google Colab)
- A GPU is recommended for the deep learning models and BERTurk

| Library | Version | Used for |
|---|---|---|
| numpy | ≥ 1.26 | Numerical operations |
| pandas | 2.2.2 | Data handling |
| scikit-learn | 1.6.1 | Classical models, PCA, grid search, data split, metrics |
| imbalanced-learn | ≥ 0.12 | SMOTE and ADASYN oversampling |
| librosa | ≥ 0.10 | Audio loading, Mel-spectrograms, MFCC, pitch shifting |
| tensorflow (Keras) | ≥ 2.15 | 1D-CNN, BiGRU and BiLSTM models |
| torch | 2.9.0 | BERTurk backend |
| transformers | ≥ 4.46 | BERTurk fine-tuning |
| emoji | 2.15.0 | Text cleaning |
| openpyxl | ≥ 3.1 | Reading the Excel text dataset |
| matplotlib | ≥ 3.7 | Figures |
| seaborn | ≥ 0.13 | Confusion matrix heatmaps |
| joblib | ≥ 1.3 | Saving models |

Installation:

```bash
pip install "numpy>=1.26" "pandas==2.2.2" "scikit-learn==1.6.1" "imbalanced-learn>=0.12" "librosa>=0.10" "tensorflow>=2.15" "torch==2.9.0" "transformers>=4.46" "emoji==2.15.0" "openpyxl>=3.1" "matplotlib>=3.7" "seaborn>=0.13" "joblib>=1.3"
```

On Google Colab all libraries except `emoji` are already installed; run `!pip install -q emoji` before `TURKBERT.ipynb`.

---

## Methodology

> 📖 Details: [Wiki – Methodology](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Methodology)

### 1. Audio preprocessing and features

1. Every recording is loaded as mono audio at 22,050 Hz.
2. **Log-Mel spectrogram** (deep learning models): 128 Mel bands (maximum frequency 8,000 Hz), converted to decibels and padded or truncated to 250 frames, which gives a 250 × 128 input.
3. **18-dim prosodic vector** (deep learning models and kNN): mean of 13 MFCCs, mean and standard deviation of RMS energy, mean and standard deviation of the zero-crossing rate, and tempo; standardized with statistics of the training split only.
4. **Handcrafted acoustic features** for SVM (651-dim) and Gaussian Naive Bayes (422-dim): MFCC and delta statistics, spectral, chroma and Mel-spectrogram statistics; Gaussian Naive Bayes also uses fundamental frequency (F0) statistics.

### 2. Text preprocessing

Lower-casing, conversion of emojis to text, and removal of URLs, mentions, hashtags and non-letter characters.

### 3. Data split and augmentation

1. The 360 recordings are split into 288 training and 72 test recordings with `GroupShuffleSplit(test_size=0.2, random_state=42)`, grouped by `sentence_id`.
2. For the deep learning models only, every training recording receives 10 augmented copies: 5 with white noise (noise factor 0.002–0.010) and 5 with pitch shifting (−3, −2, −1, +1, +2 semitones). This gives 3,168 training samples. The test recordings are never augmented.
3. The classical models are trained on the 288 original training recordings.

### 4. Models and training

| Model | Settings |
|---|---|
| Multi-task deep models | A 1D-CNN (64, 128, 256 filters, global average pooling) or a three-layer BiGRU/BiLSTM (128, 64, 32 units) encodes the Mel-spectrogram; the prosodic vector passes through a 32-unit dense layer; both are concatenated, passed through shared dense layers (256, 128 units) and split into two softmax heads for tone and content |
| Loss | Weighted sparse categorical cross-entropy (tone 0.1, content 0.9) |
| Optimizer | Adam; learning rate 5 × 10⁻⁴ (CNN, BiLSTM) or 10⁻³ (BiGRU); batch size 64 (CNN) or 32 (BiGRU, BiLSTM) |
| Training control | Up to 200 epochs, early stopping (patience 30, best weights restored), ReduceLROnPlateau (factor 0.5, patience 15) |
| Repetitions | Five runs per deep architecture on the same split; mean ± SD reported |
| BERTurk | Classification head re-initialized for three classes; stratified 5-fold cross-validation; learning rate 2 × 10⁻⁵, batch size 8, 3 epochs, maximum sequence length 128 |
| TF-IDF baseline | Unigrams and bigrams (up to 10,000 features) with a linear SVM; 5-fold cross-validation |

### 5. Evaluation

- Audio models: accuracy, per-class precision, recall and F1, macro F1 and confusion matrices on the 72 test recordings.
- Text models: mean ± SD of accuracy and macro F1 over the five folds, and the averaged 5-fold confusion matrix.

### 6. Results reported in the manuscript

| Audio model (72 test recordings) | Tone accuracy (%) | Content accuracy (%) |
|---|---|---|
| RBF-SVM | 88.89 | 61.11 |
| Gaussian Naive Bayes | 83.33 | 55.56 |
| kNN | 79.17 | 58.33 |
| 1D-CNN (5 runs) | 75.00 ± 7.54 | 63.33 ± 5.25 |
| BiGRU (5 runs) | 75.28 ± 11.60 | 55.83 ± 2.48 |
| BiLSTM (5 runs) | 66.11 ± 10.79 | 54.17 ± 3.26 |

*Note:* The values for 1D-CNN, BiGRU and BiLSTM are the **mean ± standard deviation over five independent training runs** (one run per notebook, `*_deney1` to `*_deney5`), all evaluated on the same 72 test recordings. The values for RBF-SVM, Gaussian Naive Bayes and kNN come from a single run of each notebook. The confusion matrices shown in the deep-learning notebooks belong to the individual run of that notebook.

| Text model (120 sentences, 5-fold CV) | Accuracy (%) | Macro F1 |
|---|---|---|
| BERTurk | 78.3 ± 6.1 | 0.766 ± 0.077 |
| TF-IDF + linear SVM | 60.0 | 0.578 |

*Note:* The BERTurk values are the **mean ± standard deviation over the five cross-validation folds**; the TF-IDF + linear SVM values are the mean over the same number of folds.

### 7. Limitations

- The dataset is small (360 recordings from 5 speakers) and consists of read speech recorded in a controlled setting.
- For the deep learning models no separate validation set was used: the test partition also served as the monitoring set for early stopping and learning-rate scheduling, so their accuracies may be slightly optimistic.
- The split groups recordings by speaker–sentence pair; the same sentence text read by a different speaker can occur in both partitions.

---

## Citations

> 📖 Details: [Wiki – Citations](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/Citations)

If you use this code or data, please cite the accompanying manuscript:

> Avcı, E., Kaplan, S. B., Strazimiri, T., Karasulu, B., Dinç Aydemir, S., & Borandağ, E. Joint Classification of Emotional Tone and Hateful Content in Turkish Speech: A Comparison of Acoustic and Text-Based Models. Manuscript submitted to *PeerJ Computer Science*.

Third-party data, models and software used in this work:

1. Tanyel, T., Alkurdi, B., & Ayvaz, S. (2022). Linguistic-based data augmentation approach for offensive language detection. *7th International Conference on Computer Science and Engineering (UBMK)*, 1–6. https://doi.org/10.1109/UBMK55850.2022.9919562
2. Schweter, S. (2020). BERTurk – BERT models for Turkish. *Zenodo*. https://doi.org/10.5281/zenodo.3770924
3. McFee, B., Raffel, C., Liang, D., Ellis, D. P. W., McVicar, M., Battenberg, E., & Nieto, O. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th Python in Science Conference*, 18–25.
4. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
5. Wolf, T., et al. (2020). Transformers: State-of-the-art natural language processing. *Proceedings of EMNLP 2020: System Demonstrations*, 38–45.

---

## License & Contribution Guidelines

> 📖 Details: [Wiki – License & Contribution Guidelines](https://github.com/Simge333/joint-classification-tone-hateful-turkish/wiki/License-and-Contribution-Guidelines)

### License

- **Code:** MIT License (see the [LICENSE](LICENSE) file).
- **Speech recordings (`sesler.rar`) and `labels.csv`:** provided for non-commercial research use only. The recordings must not be used to identify the speakers.
- **Third-party text:** sentences from the Turkish Offensive Language Dataset and from çiçeksepeti.com remain subject to the terms of their original sources.

### Contribution guidelines

- Report bugs or ask questions by opening an issue on GitHub (*Issues → New issue*).
- For larger changes, open an issue first to discuss the proposed change, then submit a pull request.

### Authors

Elif Avcı, Simge Buse Kaplan, Tesnim Strazimiri, Bahadır Karasulu, Sibel Dinç Aydemir, Emin Borandağ (corresponding author: emin.borandag@cbu.edu.tr)
