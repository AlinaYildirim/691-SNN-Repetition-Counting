# SNN-Based Repetition Counting

**Declan Daley, Lindsay Devine and Alina Yildirim**  
COMPSCI 691WM — Final Project

## About the project

We tested whether spiking neural networks could count exercise repetitions from wearable accelerometer and gyroscope data. We compared them with conventional models and signal-processing methods using MM-Fit and a RecoFit-derived subset.

## What we tested

- Random Forest and XGBoost.
- Peak detection and threshold-detector voting.
- Different spike encodings, including delta, zero crossing and BSA.
- Oversampling rarer repetition counts.
- Feedforward and Conv1D SNNs, including multiband filtering.
- Threshold detectors provided by Abhishek Varghese, the TA for CICS691, and an SNN that learns from their events.
- A final hybrid SNN that selects between detector-generated count candidates.

The notebooks contain the code, saved plots and results. Each notebook explains its preprocessing, training setup and evaluation split.

## Main results

The early models often kept predicting the most common count, especially ten on MM-Fit. Changing the encoding and oversampling did not consistently fix this.

On the RecoFit-derived subset, the detector-based SNN reduced MAE from **2.73 to 1.81 reps per set**, although regression and voting still performed slightly better.

The final hybrid SNN reached **1.33 ± 0.04 MAE** across three training seeds, compared with **1.42** for the candidate-mode method without an SNN. However, the method without an SNN had slightly higher exact accuracy: **62.9% versus 61.9%**.

## Evaluation

We measured MAE, exact-count accuracy, and accuracy within one and five repetitions. Early experiments used fixed splits. The final experiments used five participant-based folds, with separate training, validation and test participants within each fold. This is five-fold grouped cross-validation, rather than leave-one-participant-out evaluation.

Because the evaluation setup changed, results from different experiments are not directly comparable. MAE is the average absolute count error in repetitions per set; lower is better.

## Running the code

Open the notebooks in Google Colab or Jupyter and follow the setup cells. Data paths and required packages are specified in each notebook. The datasets are not included in this repository.

Saved plots and results can be viewed without retraining. In notebooks with `ACTIVE_EXPERIMENT`, select the experiment before running its cells. Running a skipped cell may clear its saved output.

## Limitations

MM-Fit contains mostly ten-repetition sets, and our RecoFit experiments use a small subset recorded on the forearm. These differences limit how broadly the results can be interpreted. Some evaluation cohorts were reused during development, so the later comparisons are exploratory. We also did not measure power consumption on wearable hardware.

## References

### Data

- [MM-Fit dataset and code](https://github.com/KDMStromback/mm-fit)
- [RecoFit dataset and code](https://github.com/microsoft/Exercise-Recognition-from-Wearable-Sensors)
- [IMU-repcognition — source of the RecoFit-derived subset](https://github.com/erenalpckroglu/imu-repcognition)

### Related work

- Bian, Donati & Magno (2024). *Evaluation of Encoding Schemes on Ubiquitous Sensor Signal for Spiking Neural Network.* [Paper](https://arxiv.org/abs/2407.09260)
- Bian & Magno (2023). *Evaluating Spiking Neural Network on Neuromorphic Platform for Human Activity Recognition.* [Paper](https://arxiv.org/abs/2308.00787)

### Software

- [snnTorch](https://snntorch.readthedocs.io/)
- [PyTorch](https://pytorch.org/docs/stable/index.html)
- [XGBoost](https://xgboost.readthedocs.io/)
- [scikit-learn](https://scikit-learn.org/stable/)

The numerical results come from our experiments. Abhishek Varghese, the teaching assistant (TA) for CICS691, provided the threshold-detector approach used in the later experiments.
