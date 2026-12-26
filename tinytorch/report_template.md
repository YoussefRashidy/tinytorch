# Assignment 3, Part B: Neural Network for Music Genre Classification

### 1. Problem and Data

The task is to classify 30-second music clips into 10 genres using the GTZAN `features_30_sec.csv` file (1,000 clips, 57 audio features each). The `filename` and `length` columns were dropped, and `label` is the target.

- **Split:** Stratified random split with seed 42 into 70% train (700), 15% validation (150), and 15% test (150).
- **Preprocessing:** Features were standardized using the mean and standard deviation of the training set only, and the same transformation was applied to validation and test.
- **Test set:** It was not used for any tuning decision. It was evaluated once the configuration was fixed.

### 2. Implementation

The network is written in NumPy only, as a small framework:

| Component | Details |
|---|---|
| `Module` / `Parameter` | Base class, parameter registry, `state_dict` / `load_state_dict` for restoring the best weights |
| `Linear` | `Z = WX + b`, He initialization (variance 2/fan_in) |
| `ReLU` | Hidden activation, gradient `dZ · (X > 0)` |
| `SoftmaxCrossEntropy` | Fused, numerically stable (max-shift and log-sum-exp); gradient `(softmax − onehot) / N` |
| `Sequential` | Chains layers; backpropagation runs through them in reverse |
| `SGD` | Mini-batch gradient descent with momentum and optional L2 weight decay |

Backpropagation was verified with a numerical gradient check (central differences, max relative error about 5×10⁻⁸). As an independent check, we rebuilt the same architecture and hyperparameters in PyTorch (Section 7).

**Training procedure.** In each epoch, the training set is reshuffled and split into mini-batches. For each batch, the code performs a forward pass, computes the loss, runs backpropagation, and takes an SGD step. After each epoch, it records the training and validation loss and accuracy.

**Early stopping.** Training stops when the validation loss has not improved (by at least 1e-4) for 20 consecutive epochs (patience = 20). The weights from the epoch with the lowest validation loss are restored. The maximum is 300 epochs.

### 3. Hyperparameter Tuning (Validation Set Only)

We ran a random search with 40 trials. Every trial used early stopping and was scored by its best validation loss. The search space was:

| Hyperparameter | Values |
|---|---|
| Hidden layers | [64], [128], [256], [128,64], [256,128], [256,128,64] |
| Learning rate | 0.003, 0.01, 0.03, 0.1 |
| Momentum | 0, 0.9 |
| Batch size | 16, 32, 64 |
| Weight decay (L2) | 0, 1e-4, 1e-3, 1e-2 |

Top 5 trials by validation loss:

| Hidden | LR | Momentum | Batch | Weight decay | Val loss | Val acc |
|---|---|---|---|---|---|---|
| **[256]** | **0.03** | **0.9** | **32** | **0.01** | **0.605** | **82.0%** |
| [128, 64] | 0.03 | 0 | 32 | 0.01 | 0.619 | 79.3% |
| [256, 128] | 0.03 | 0.9 | 32 | 0.01 | 0.626 | 76.7% |
| [128, 64] | 0.003 | 0.9 | 32 | 0.01 | 0.627 | 78.7% |
| [256, 128, 64] | 0.01 | 0.9 | 64 | 0.01 | 0.631 | 76.0% |

The selection criterion was validation loss rather than validation accuracy, because accuracy on 150 samples is noisy. The strongest weight decay (0.01) appears in all of the top 5 trials, so regularization is the most influential hyperparameter on this small dataset.

### 4. Final Architecture

**57 → Linear(256) → ReLU → Linear(10) → Softmax**, with 17,418 trainable parameters.

| Setting | Value |
|---|---|
| Learning rate | 0.03 |
| Momentum | 0.9 |
| Batch size | 32 |
| Weight decay | 0.01 |
| Patience | 20 |
| Maximum epochs | 300 |
| Initialization | He |

### 5. Training and Validation Loss

**Loss curves**

The left plot shows the same model trained for the full 300 epochs, and the right plot shows it with early stopping. The red dashed line marks the epoch where training stopped. In the right plot, the weights were restored to the best epoch (green dotted line).

- Training loss keeps decreasing towards zero, while validation loss reaches its minimum at **epoch 25** and then increases. This is overfitting: the network memorizes the 700 training clips.
- Early stopping halted training at **epoch 45**, which is 25 plus the patience of 20. It kept the epoch-25 weights, which achieved the lowest validation loss of 0.605.
- Without early stopping, the final model is the overfitted epoch-300 model.

![loss_curves.png](results/loss_curves.png)

### 6. Results

| Model | Validation acc | Test acc |
|---|---|---|
| NN without early stopping | 77.3% | 70.0% |
| **NN with early stopping** | **82.0%** | **74.7%** |
| NN with early stopping, 5 seeds (mean ± std) | n/a | 74.1% ± 1.7% |
| Softmax regression (Lab 4 model, same split) | [fill in] | 75.3% |

Early stopping improved test accuracy by 4.7 points over the same network trained to convergence.

**Confusion matrix**

![confusion_matrix.png](results/confusion_matrix.png)

The network classifies [e.g. classical, metal and pop] well. Most errors occur between [e.g. rock, country and blues, and between jazz and classical], genres that share instrumentation and timbre and therefore have similar feature statistics.

### 7. Comparison and Discussion

**Neural network vs. softmax regression.**

The two models perform comparably: 74.1% ± 1.7% (NN, 5 seeds) against 75.3% (softmax regression). The difference is smaller than the sampling uncertainty of a 150-sample test set (standard error about ±3.5 points), so we cannot say either model is better. Several factors explain why the hidden layer did not help:

1. The 57 features are hand-crafted summary statistics (MFCC, chroma, and spectral means and variances). They already capture much of the class structure in a nearly linear form, leaving little for a non-linear hidden layer to add.
2. With only 700 training samples, extra capacity mostly produces overfitting, as the loss curves show.
3. Tuning confirms that regularization is the limiting factor. The best models use the strongest weight decay, and the winning architecture is a single hidden layer, since deeper networks did not perform better on validation.

**Effect of early stopping.**

Early stopping is the single most useful regularizer here. It gave about +5 points in validation and test accuracy over training to convergence, at far lower cost (45 epochs instead of 300).

**PyTorch bonus.**

The same architecture, hyperparameters, initialization, split, and early-stopping rule in PyTorch gave **74.9% ± 1.1%** over 5 seeds, against **74.1% ± 1.7%** for the NumPy implementation. The difference is well within seed-to-seed variation, which indicates that our from-scratch forward pass, backpropagation, and optimizer behave like the framework implementation.

**Limitations.**

The results come from a single split and a small validation set (150 samples), so tuning has some noise, and differences of about 1–3 points should not be over-interpreted. Possible improvements include dropout, a wider weight-decay search (the best value sits at the edge of the grid), ensembling several seeds, and cross-validation.

### 8. Conclusion

A NumPy-only network (57-256-10, ReLU, softmax, cross-entropy, mini-batch SGD with momentum, L2, and early stopping) reached about **74–75% test accuracy** on 10-class genre classification. This is comparable to softmax regression on the same features, and it matches an equivalent PyTorch model. Early stopping and weight decay were the key ingredients for generalization on this small dataset.