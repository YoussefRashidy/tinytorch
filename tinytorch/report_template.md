# Assignment 3 – Part B: Neural Network for Music Genre Classification

## 1. Setup
- Data: GTZAN `features_30_sec.csv`, `filename`/`length` dropped, 57 features, 10 classes.
- Stratified split 70/15/15 (train 700 / val 150 / test 150), seed 42; standardization with training mean/std only.
- Implementation: NumPy only (Module/Parameter, Linear, ReLU, SoftmaxCrossEntropy, Sequential, SGD with momentum + L2).

## 2. Architecture
57 → [hidden layers, ReLU] → 10 (softmax inside the loss). Fill in from `results/summary.json`.
He initialization, mini-batch gradient descent, early stopping (patience = 20, best weights restored).

## 3. Hyperparameter tuning (validation set only)
Random search, 40 trials (`results/tuning_table.csv`). Searched: hidden sizes, learning rate, momentum, batch size, weight decay. Selection criterion: validation loss. Paste top-5 rows + chosen config.

## 4. Loss curves
![loss curves](results/loss_curves.png)
Comment: when validation loss starts rising, training loss keeps falling (overfitting, only 700 samples); early stopping stopped at epoch __, best epoch __.

## 5. Results
| Model | Val acc | Test acc |
|---|---|---|
| Softmax regression (Lab 4) | | |
| NN, no early stopping | | |
| NN, early stopping | | |
| NN, 5 seeds mean ± std | | |
| PyTorch (bonus) | | |

## 6. Discussion
- NN vs softmax regression: non-linearity / capacity, overfitting, confusion matrix (`results/confusion_matrix.png`: which genres are confused, e.g. rock/country/blues).
- Effect of early stopping and weight decay.
- Limitations: small dataset, single split, noisy 150-sample validation set.
