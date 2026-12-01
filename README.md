# Joint Classification of Emotional Tone and Hateful Content in Turkish Speech

**A comparison of acoustic and text-based models for Turkish hate speech
detection**

This repository contains the code and data associated with the study:

*"Joint Classification of Emotional Tone and Hateful Content in Turkish
Speech: A Comparison of Acoustic and Text-Based Models."*

The project investigates two complementary classification tasks in
Turkish speech and text:

  Task                       Classes
  -------------------------- ----------------------------
  Emotional tone of speech   aggressive, neutral, happy
  Sentence content           hateful, neutral, positive

For audio, the study compares three classical machine-learning
approaches (RBF-SVM, Gaussian Naive Bayes, and k-nearest neighbors) with
three multi-task deep-learning architectures (1D-CNN, bidirectional GRU,
and bidirectional LSTM). For text, fine-tuned BERTurk is compared with a
TF-IDF and linear SVM baseline.

## 1. Repository structure

``` text
joint-classification-tone-hateful-turkish/
├── README.md
├── LICENSE
└── joint-classification-tone-hateful-turkish/
    ├── labels.csv
    ├── sesler.rar
    ├── yuzYirmitext.xlsx
    ├── SVM/
    │   └── svm2.ipynb
    ├── Naive Bayes/
    │   └── complementNB1.ipynb
    ├── KNN/
    │   └── knn.ipynb
    ├── CNN/
    │   └── CNN_deney1–5.ipynb
    ├── GRU/
    │   └── GRU_deney1–5.ipynb
    ├── LSTM/
    │   └── LSTM_deney1–5.ipynb
    └── TURKBERT.ipynb
```

The notebooks are provided with their saved outputs where available,
allowing readers to inspect the reported outputs and figures without
immediately rerunning the experiments.

## 2. Dataset information

The study uses a text dataset and a newly recorded Turkish speech
dataset. The text material draws on two sources.

### 2.1. Turkish Offensive Language Dataset

Hateful/offensive and neutral sentences were selected and re-annotated
for the target categories from the Turkish Offensive Language Dataset
described by Tanyel et al. (2022).

-   Original publication: Tanyel, T., Alkurdi, B., & Ayvaz, S. (2022).
    "Linguistic-based data augmentation approach for offensive language
    detection." *7th International Conference on Computer Science and
    Engineering (UBMK)*, pp. 1--6.
-   DOI: https://doi.org/10.1109/UBMK55850.2022.9919562
-   Original repository: https://github.com/toygarr/lingda

### 2.2. Positive Turkish sentences

Positive customer-review sentences were manually selected from publicly
accessible product-review pages on Çiçeksepeti.com to supplement the
positive class. The original source and its applicable terms remain
relevant to this material.

### 2.3. Text dataset: `yuzYirmitext.xlsx`

The text dataset contains 120 Turkish sentences, with 40 sentences in
each class.

  Column       Description
  ------------ ----------------------------------------------
  `text`       Turkish sentence
  `label`      `0` = neutral, `1` = hateful, `2` = positive
  `kategori`   Sentence index (1--120)

### 2.4. Audio dataset: `sesler.rar`

The audio dataset was collected for this study from five adult
volunteers who are native Turkish speakers.

  -----------------------------------------------------------------------
  Property                            Description
  ----------------------------------- -----------------------------------
  Speakers                            5 volunteers

  Sentences                           24 per speaker: 8 hateful, 8
                                      neutral, and 8 positive

  Reading styles                      Each sentence was recorded in
                                      aggressive, neutral, and happy
                                      tones

  Total recordings                    360 WAV files

  Audio format                        Mono, resampled to 22,050 Hz

  Annotation                          Tone and content labels were
                                      validated by three independent
                                      annotators
  -----------------------------------------------------------------------

The audio metadata are provided in `labels.csv`.

  -----------------------------------------------------------------------
  Column                              Description
  ----------------------------------- -----------------------------------
  `name`                              Audio filename within the extracted
                                      audio directory

  `content`                           Content label: `hateful`,
                                      `neutral`, or `positive`

  `tone`                              Tone label: `aggresive`, `neutral`,
                                      or `happy` (the spelling
                                      `aggresive` is retained as used in
                                      the metadata file)

  `sentence_id`                       Identifier for a speaker--sentence
                                      pair; the three tone recordings
                                      associated with the same pair share
                                      this identifier
  -----------------------------------------------------------------------

Each content--tone combination contains 40 recordings.

**Ethics and participant consent:** Recordings were collected with the
informed consent of all volunteers. Before public release, the authors
should provide the exact ethics committee name and approval number here:
**\[ETHICS COMMITTEE NAME: Çanakkale Onsekiz Mart University, Ethics Committee for Science and Engineering Sciences. APPROVAL NUMBER: 2025-YÖNP-0007\]**.

## 3. Code information

The implementation is organized as Jupyter notebooks.

  --------------------------------------------------------------------------------------------
  Notebook                            Model / approach   Input             Main outputs
  ----------------------------------- ------------------ ----------------- -------------------
  `SVM/svm2.ipynb`                    RBF-SVM;           651-dimensional   Tone/content
                                      standardization,   handcrafted       classification
                                      PCA (98%           acoustic features reports, confusion
                                      variance), and                       matrices, ROC
                                      grid search over C                   curves
                                      and gamma                            

  `Naive Bayes/complementNB1.ipynb`   Two-stage Gaussian 422-dimensional   Tone/content
                                      Naive Bayes; PCA,  tone features and classification
                                      oversampling,      425-dimensional   reports and
                                      calibration, and   content features  confusion matrices
                                      sentence-level                       
                                      majority voting                      

  `KNN/knn.ipynb`                     k-nearest          18-dimensional    Tone/content
                                      neighbors; k       prosodic feature  classification
                                      selected from 3,   vector            reports and
                                      5, 7, 9, and 11                      confusion matrices
                                      using five-fold                      
                                      cross-validation                     

  `CNN/CNN_deney1–5.ipynb`            Multi-task 1D-CNN; Mel-spectrogram   Tone/content
                                      five runs          and prosodic      results for each
                                                         features          run

  `GRU/GRU_deney1–5.ipynb`            Multi-task         Mel-spectrogram   Tone/content
                                      bidirectional GRU; and prosodic      results for each
                                      five runs          features          run

  `LSTM/LSTM_deney1–5.ipynb`          Multi-task         Mel-spectrogram   Tone/content
                                      bidirectional      and prosodic      results for each
                                      LSTM; five runs    features          run

  `TURKBERT.ipynb`                    Fine-tuned BERTurk Turkish sentence  Per-fold and mean
                                      and TF-IDF +       text              accuracy/macro-F1
                                      linear SVM                           results and
                                                                           confusion matrix
  --------------------------------------------------------------------------------------------

The filename `complementNB1.ipynb` is retained for historical reasons;
the model reported in the notebook is Gaussian Naive Bayes.

## 4. Requirements

The notebooks were developed and run using Python 3.12 in Google Colab.
A GPU is recommended for the deep-learning audio models and BERTurk.

The main Python dependencies are:

-   `librosa` --- audio loading and signal processing
-   `numpy` --- numerical operations
-   `pandas` --- data handling
-   `scikit-learn` --- machine-learning models, preprocessing,
    cross-validation, and evaluation
-   `imbalanced-learn` --- SMOTE and ADASYN
-   `tensorflow` --- 1D-CNN, BiGRU, and BiLSTM models
-   `torch` and `transformers` --- BERTurk
-   `emoji` --- text preprocessing
-   `openpyxl` --- Excel file reading
-   `matplotlib` and `seaborn` --- visualization
-   `joblib` --- model-related utilities

Install the dependencies with:

``` bash
pip install librosa numpy pandas scikit-learn imbalanced-learn tensorflow torch transformers emoji openpyxl matplotlib seaborn joblib
```

The versions reported in the original experimental environment include
Python 3.12, pandas 2.2.2, scikit-learn 1.6.1, PyTorch 2.9.0, and emoji
2.15.0. Other package versions may depend on the runtime environment.

## 5. Usage instructions

### 5.1. Clone the repository and extract the audio files

``` bash
git clone https://github.com/Simge333/joint-classification-tone-hateful-turkish.git
cd joint-classification-tone-hateful-turkish/joint-classification-tone-hateful-turkish
```

Extract `sesler.rar` using a compatible archive utility such as 7-Zip or
WinRAR. The extracted WAV files should be available in the `sesler/`
directory.

### 5.2. Configure data paths

The audio notebooks use the metadata file and extracted audio directory.
In the data-loading cell of each audio notebook, configure:

``` python
CSV_PATH = "labels.csv"
AUDIO_DIR = "sesler"
```

If the files are stored elsewhere, replace these values with the
corresponding paths.

For Google Colab, upload the repository data to Google Drive, mount the
drive in the notebook, and set the paths to the uploaded files. For
local execution, remove or adapt any Google Drive mounting commands and
use local paths.

### 5.3. Run the audio experiments

Run the notebooks according to the model you want to evaluate:

-   **Classical machine learning:** `SVM/svm2.ipynb`,
    `Naive Bayes/complementNB1.ipynb`, and `KNN/knn.ipynb`.
-   **Deep learning:** run the five experiment notebooks for the
    selected architecture (`CNN_deney1–5`, `GRU_deney1–5`, or
    `LSTM_deney1–5`).

Each deep-learning experiment evaluates tone and content classification.
The study reports the mean and standard deviation across five runs.

### 5.4. Run the text experiments

Open `TURKBERT.ipynb` and ensure that `yuzYirmitext.xlsx` is available
at the path specified in the data-loading cell. The dataset is loaded
with:

``` python
import pandas as pd

df = pd.read_excel("yuzYirmitext.xlsx")
```

A GPU runtime is recommended for BERTurk. Run the notebook cells to
fine-tune and evaluate BERTurk and to obtain the TF-IDF + linear SVM
baseline results.

## 6. Methodology

### 6.1. Audio preprocessing and feature extraction

1.  Audio recordings are loaded as mono signals and resampled to 22,050
    Hz.
2.  For deep-learning models, Mel-spectrograms are computed using 128
    Mel bands and an upper frequency limit of 8,000 Hz. The
    representations are converted to decibels and padded or truncated to
    250 frames, producing a 250 × 128 input.
3.  An 18-dimensional prosodic feature vector is used by the kNN and
    deep-learning models. It includes the mean of 13 MFCCs, mean and
    standard deviation of RMS energy, mean and standard deviation of
    zero-crossing rate, and tempo.
4.  Handcrafted acoustic feature sets are used by the SVM (651
    dimensions) and Gaussian Naive Bayes (422 dimensions) approaches.

### 6.2. Data partitioning and augmentation

The 360 recordings are divided into 288 training recordings and 72 test
recordings using `GroupShuffleSplit` with `test_size=0.2` and
`random_state=42`, grouped by `sentence_id`. The same partition is used
across the audio notebooks.

For the deep-learning experiments, each original training recording is
augmented with ten additional versions: five using white noise and five
using pitch shifting. This produces 3,168 training samples. The test
recordings are not augmented. The classical machine-learning models use
the original 288 training recordings.

### 6.3. Model training

The multi-task deep-learning architectures jointly predict tone and
content. The acoustic representation is processed by a 1D-CNN, BiGRU, or
BiLSTM branch, while the prosodic vector is processed by a dense layer.
The resulting representations are concatenated and passed to shared
dense layers, followed by separate softmax output heads for tone and
content.

The notebooks implement the training configurations, loss weighting,
early stopping, and learning-rate scheduling used in the experiments.
Each deep-learning architecture is repeated five times, and the results
are summarized using mean and standard deviation.

For text classification, BERTurk
(`savasy/bert-base-turkish-sentiment-cased`) is fine-tuned for
three-class classification using stratified five-fold cross-validation.
A TF-IDF representation with unigram and bigram features and a linear
SVM is used as the baseline.

## 7. Reported results

### 7.1. Audio classification

The following results are reported for the 72-recording test set.

  Model                    Tone accuracy (%)   Content accuracy (%)
  ---------------------- ------------------- ----------------------
  RBF-SVM                              88.89                  61.11
  Gaussian Naive Bayes                 83.33                  55.56
  kNN                                  79.17                  58.33
  1D-CNN (five runs)            75.00 ± 7.54           63.33 ± 5.25
  BiGRU (five runs)            75.28 ± 11.60           55.83 ± 2.48
  BiLSTM (five runs)           66.11 ± 10.79           54.17 ± 3.26

### 7.2. Text classification

The following results are reported for the 120-sentence text dataset
using five-fold cross-validation.

  Model                   Accuracy (%)        Macro-F1
  --------------------- -------------- ---------------
  BERTurk                   78.3 ± 6.1   0.766 ± 0.077
  TF-IDF + linear SVM             60.0           0.578

These results indicate that acoustic features are useful for recognizing
emotional tone, while text-based modeling provides stronger performance
for sentence-content classification in the reported experiments.

## 8. Limitations

The following limitations should be considered when interpreting the
results:

-   The audio dataset is relatively small (360 recordings from five
    speakers) and consists of read speech collected in a controlled
    setting.
-   In the deep-learning experiments, the test partition was also used
    for monitoring early stopping and learning-rate scheduling.
    Therefore, the reported deep-learning test results may be
    optimistic.
-   The audio split groups recordings by `sentence_id`; the same
    sentence text spoken by different speakers may consequently appear
    in both partitions.

## 9. Citations

If you use this repository, please cite the associated research article:

**\[Joint Classiûcation of Emotional Tone and Hateful Content in
Turkish Speech: A Comparison of Acoustic and Text-Based
Models, DOI WHEN AVAILABLE\]**

Relevant third-party resources include:

-   Tanyel, T., Alkurdi, B., & Ayvaz, S. (2022). "Linguistic-based data
    augmentation approach for offensive language detection." *7th
    International Conference on Computer Science and Engineering
    (UBMK)*, 1--6. https://doi.org/10.1109/UBMK55850.2022.9919562
-   Schweter, S. (2020). *BERTurk -- BERT models for Turkish*. Zenodo.
    https://doi.org/10.5281/zenodo.3770924
-   McFee, B., et al. (2015). "librosa: Audio and music signal analysis
    in Python." *Proceedings of the Python in Science Conference*,
    18--25.
-   Pedregosa, F., et al. (2011). "Scikit-learn: Machine Learning in
    Python." *Journal of Machine Learning Research*, 12, 2825--2830.

## 10. License and contribution guidelines

The code is distributed under the MIT License; see the `LICENSE` file.

The audio recordings and `labels.csv` are provided for research
purposes. The recordings must not be used to identify the speakers or
for commercial purposes. Text obtained from third-party sources remains
subject to the terms and conditions of those sources.

Bug reports and suggestions are welcome through GitHub Issues. For
substantial proposed changes, please open an issue before submitting a
contribution.

## 11. Authors

Elif Avcı, Simge Buse Kaplan, Tesnim Strazimiri, Bahadır Karasulu, Sibel
Dinç Aydemir, and Emin Borandağ (corresponding author).
