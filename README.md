# tinytorch

A small neural-network library written in **pure NumPy**, with a PyTorch-style API (`nn.Module`, `nn.Linear`, `nn.Sequential`, `optim.SGD`). Built for Introduction to AI (Alexandria University, Fall 2026), Assignment 3 Part B: music genre classification on GTZAN.

**Team:** Youssef Ali, Nour Ahmed

The experiments and the report are in [`Lab3_PartB.ipynb`](Lab3_PartB.ipynb).

No deep-learning frameworks are used in the library. Backpropagation is implemented by hand, layer by layer.

## Quick start

```python
import numpy as np
import tinytorch.nn as nn
import tinytorch.optim as optim

model = nn.Sequential(
    nn.Linear(57, 64), nn.ReLU(),
    nn.Linear(64, 10),
)
loss_fn = nn.SoftmaxCrossEntropy(model)      # attach the model to the loss
opt = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# X: (features, N)   Y: integer labels (N,)
opt.zero_grad()
loss = loss_fn(model(X), Y)
loss_fn.backward()                           # backpropagates through the whole model
opt.step()
```

## Conventions

- **Samples are columns.** `X` has shape `(features, N)`, `Z = W @ X + b`, and `b` has shape `(fan_out, 1)`.
- **`W` has shape `(fan_out, fan_in)`**: row `i` holds the weights of neuron `i`.
- **Gradients accumulate** in `Parameter.grad`, so call `opt.zero_grad()` or `model.zero_grad()` before each backward pass.
- **Losses take logits** (softmax and sigmoid are fused into the loss for numerical stability). The 1/N averaging lives in the loss's `backward()` and nowhere else.
- **`loss_fn.backward()` takes no argument**; its upstream gradient is 1. A loss created with a model (`Loss(model)`) propagates through it automatically. A loss created without one returns `dZ`, and you call `model.backward(dZ)` yourself. Never do both, or every gradient is accumulated twice.

## Layout

```
.
├── Lab3_PartB.ipynb         # experiments and report
├── requirements.txt
├── tests/
│   ├── test_tinytorch.py    # modules, layers, losses, gradient checks, SGD, training
│   └── test_losses.py       # loss values, gradients and extreme logits
└── tinytorch/
    ├── __init__.py
    ├── data/
    │   └── features_30_sec.csv
    ├── nn/
    │   ├── module.py        # Parameter, Module (registry, state_dict, train/eval)
    │   ├── linear.py        # Linear
    │   ├── activations.py   # ReLU, LeakyReLU, ELU
    │   ├── loss.py          # Loss base class, SoftmaxCrossEntropy, MSELoss, BinaryCrossEntropy
    │   └── sequential.py    # Sequential container
    └── optim/
        └── sgd.py           # SGD with optional momentum and weight decay
```

## Design notes

- **`Parameter`** bundles `data` and `grad`, so the optimizer always sees matched pairs.
- **`Module.__setattr__`** auto-registers `Parameter` and `Module` attributes, so `named_parameters()`, `zero_grad()`, `state_dict()` and `load_state_dict()` work recursively with no per-layer code.
- **Attached loss:** arrays carry no history, so unlike PyTorch's autograd the loss cannot discover the model on its own. Passing the model to the loss constructor lets `loss_fn.backward()` run the full backward pass.
- **Early stopping** uses `state_dict()` (which copies) to snapshot the best weights and `load_state_dict()` to restore them.
- **Initialization:** He initialization for `Linear`, `N(0, 2/fan_in)`.
- **Gradient check:** the tests and the notebook compare analytic gradients against central finite differences (section 3 of the notebook reports a maximum relative error of 4.8e-8).

## The assignment

Dataset: GTZAN `features_30_sec.csv` (1,000 clips, 10 genres, 57 features after dropping `filename` and `length`).

- Stratified 70/15/15 train/validation/test split, seed 42
- Standardization with training-set statistics only
- ReLU hidden layers, softmax output, cross-entropy loss, mini-batch gradient descent
- Early stopping on validation loss (patience 20, minimum improvement 1e-4, at most 300 epochs), restoring the best weights
- Hyperparameters tuned on the validation set only; the test set is used once at the end

The notebook reads the dataset from `tinytorch/data/features_30_sec.csv` (originally from the GTZAN Kaggle page).

## Results

### Chosen model

Picked by validation loss from 40 random-search trials:

`57 → Linear(256) → ReLU → Linear(10) → softmax` (17,418 parameters)

| Learning rate | Momentum | Batch size | Weight decay |
|---|---|---|---|
| 0.03 | 0.9 | 32 | 0.01 |

### Test accuracy (150 clips)

| Model | Test accuracy |
|---|---|
| Softmax regression (Lab 3 Part A, scikit-learn) | 76.0% |
| tinytorch MLP, no early stopping (seed 42) | 70.0% |
| tinytorch MLP, early stopping (seed 42) | 74.7% |
| tinytorch MLP, early stopping (5 seeds) | 74.1% ± 1.7% |
| PyTorch MLP, early stopping (5 seeds, bonus) | 74.9% ± 1.1% |

- With seed 42, the best validation loss is at epoch 25 and training stops at epoch 45.
- Classical, metal and pop are recognised best (13 of 15 each); disco (8 of 15) and rock (9 of 15) are the hardest.
- The MLP, softmax regression and PyTorch are close: on 150 clips, a gap of a few points can be chance.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # includes PyTorch, used only for the bonus comparison
pip install jupyter jinja2       # to run the notebook
```

Run from the project root so that `import tinytorch` resolves:

```bash
jupyter notebook Lab3_PartB.ipynb
```

On Colab, upload the project zip next to the notebook; its setup cell extracts it.

## Testing

```bash
python -m pytest
```

The suite has 92 tests. Gradient checks use float64 and tiny networks, since each check costs two forward passes per parameter entry.
