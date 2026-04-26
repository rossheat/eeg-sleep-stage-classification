# Deep Learning EEG Sleep Stage Classification Ablation Study

## Introduction
This project uses a 1D Residual Convolutional Neural Network to perform an ablation study on sleep stage classification. The primary objective is to evaluate whether integrating body temperature data alongside traditional EEG signals improves the neural network's ability to accurately classify sleep stages. 

## Dataset
The data is sourced from the The data is sourced from the [Sleep-EDF Database Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) (specifically the Sleep Cassette Study). This dataset contains whole-night PolySomnoGraphic (PSG) sleep recordings obtained in a study of age effects on sleep in healthy subjects.

While the full Sleep Cassette study contains 153 subjects, this project uses a subset of 30 subjects due to computational resource constraints.

* The `*PSG.edf` files contain the polysomnographic recordings, including EEG (Fpz-Cz and Pz-Oz), EOG, submental chin EMG, oro-nasal respiration, and rectal body temperature. Signals were sampled at 100 Hz.
* The `*Hypnogram.edf` files contain the ground-truth sleep patterns manually scored by well-trained technicians based on the 1968 Rechtschaffen and Kales manual.

### Labels
The hypnogram annotations represent various sleep stages, mapped sequentially for the model as follows:
1. **Wake (0):** Subject is awake.
2. **REM (5):** Rapid Eye Movement sleep.
3. **N1 (1):** Non-REM Stage 1 (Light sleep).
4. **N2 (2):** Non-REM Stage 2 (Deeper sleep).
5. **N3 (3):** Non-REM Stage 3 (Slow-wave sleep).
6. **N4 (4):** Non-REM Stage 4 (Deepest slow-wave sleep).

### Exploratory Data Visualisations

![Hypnogram Example](./assets/hypnogram.png)
The full Night Hypnogram shows the natural chronological progression of a subject's sleep architecture over a ~20-hour recording, moving cyclically through Wake, various NREM depths, and REM. 

![30-Second Raw Window Snapshot Example](./assets/30-second-window.png)
The 30-Second Raw Window Snapshot displays the raw waveform snippets for `EEG Fpz-Cz`, `EEG Pz-Oz`, and `Temp rectal` corresponding to a single classification window (3000 time steps at 100Hz). 

### Class Imbalance
The dataset exhibits heavy class imbalance, largely skewed towards the "Wake" stage since the recordings span a full ~20-hour day-night period:
| Stage | Windows | Percentage |
|-------|---------|------------|
| Wake | 56,184 | 68.7% |
| N1 | 2,225 | 2.7% |
| N2 | 13,494 | 16.5% |
| N3 | 2,330 | 2.9% |
| N4 | 1,822 | 2.2% |
| REM | 5,691 | 7.0% |

## Methods
The project implements a deep learning pipeline to process the 30-second physiological windows and predict the corresponding sleep stage.

**Ablation Study Setup:**
We designed two comparative experiments:
1. **Baseline (EEG Only):** Trained on `EEG Fpz-Cz` and `EEG Pz-Oz` channels.
2. **Ablation (EEG + Temperature):** Trained on the two EEG channels *plus* `Temp rectal` to see if thermoregulation data benefits the model.

**Model Architecture:**
We used a custom 1D Residual Network built with the Keras Functional API. It relies on strided 1D convolutions, batch normalisation, and skip connections (to prevent vanishing gradients), followed by a fully connected classification head with Dropout regularisation.

![Our Residual Convolutional Neural Network Architecture](assets/model_architecture.png)

## Results
The models were trained for a maximum of 50 epochs, with early stopping triggering to restore the best weights. Both models demonstrated stable convergence in their Training vs. Validation Loss and Accuracy graphs.

![Training EEG Only](./assets/training-eeg-only.png)
![Training EEG+Temp](./assets/training-eeg-temp.png)



**Test Accuracy:**
| Model | Test Accuracy |
|-------|--------------|
| Baseline (EEG only) | 94.44% |
| With Temperature | 94.32% |

**Classification Performance (Baseline):**
| Stage | F1-Score |
|-------|----------|
| Wake | 0.99 |
| N2 | 0.91 |
| REM | 0.86 |
| N4 | 0.84 |
| N3 | 0.71 |
| N1 | 0.40 |

**Confusion Matrix (Baseline):**
![EEG Only Confusion Matrix](./assets/eeg-only-conf-mat.png)

Note: The classification report and confusion matrix for the temperature-included model were nearly identical to the baseline, scoring slightly lower on minority classes.

## Observations
1. The baseline model slightly outperformed the model augmented with body temperature (94.44% vs. 94.32%). This suggests that rectal temperature dynamics over a 30-second window either introduce noise or are redundant compared to the frequency patterns already present in the EEG channels.
2. The confusion matrices clearly show the model's bias. It classifies the majority class (`Wake`) perfectly. However, it severely struggles with the minority `N1` (light sleep) class, frequently misclassifying it as `Wake`, `N2`, or `REM`. 
3. The model occasionally confuses `N3` and `N4`. This is expected, as both represent deep slow-wave sleep and even human technicians frequently debate the boundary between the two.

## Usage
This project uses `uv` for Python dependency management. 

1. **Clone the repository:**
   ```bash
   git clone https://github.com/rossheat/eeg-sleep-stage-classification
   cd eeg-sleep-stage-classification
   ```
2. **Sync the dependencies and activate the virtual environment using `uv`:**
   ```bash
   uv sync
   source .venv/bin/activate
   ```
3. **Run the training notebook:**
   ```bash
   uv run jupyter lab notebooks/training.ipynb
   ```

Ensure the dataset is properly extracted into the `data/sleep-edfx/sleep-cassette/` directory before running.

## Further Improvements
* Implement Class Weights, Focal Loss, or synthetically oversample the minority classes (like N1 and N3) using SMOTE to improve their individual F1-Scores.
* Sleep stages are inherently chronological. Adding an LSTM, GRU, or Transformer layer on top of the ResNet CNN block would allow the model to learn transition probabilities (e.g., N1 is likely to be followed by N2, not directly by Wake).
* Expand the baseline to include the available EOG (eye movement) and EMG (muscle tension) channels.
* Extract standard EEG frequency bands (Alpha, Beta, Theta, Delta) via Short-Time Fourier Transform before feeding the data into the network.

## References
* NeuralNine YouTube Tutorials - [EEG Sleep Classification](https://github.com/NeuralNine/youtube-tutorials/blob/main/EEG%20Sleep/Main.ipynb).
* B Kemp, AH Zwinderman, B Tuk, HAC Kamphuisen, JJL Oberyé. *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.* IEEE-BME 47(9):1185-1194 (2000).
* Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000). *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals.* Circulation [Online]. 101 (23), pp. e215–e220. RRID:SCR_007345.
