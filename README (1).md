# Self-Pruning Neural Network

A PyTorch implementation of a feedforward neural network that learns to prune itself during training. By embedding learnable gate parameters directly into each linear layer, the network jointly optimises for classification accuracy and weight sparsity — no post-training pruning required.

---

## Problem

Standard neural networks retain all their weights after training, even weights that contribute very little to the output. This makes models larger and slower than necessary. The goal here is to train a network that **automatically identifies and suppresses redundant weights** while maintaining competitive accuracy.

---

## Approach

### PrunableLinear Layer

A custom replacement for `nn.Linear` that adds a soft gate to every output neuron. Three learnable parameters are maintained per layer:

| Parameter | Shape | Role |
|---|---|---|
| `weight` | `(out, in)` | Standard weight matrix |
| `bias` | `(out,)` | Standard bias |
| `gate_scores` | `(out,)` | Raw scores that control pruning |

### Gate Mechanism

Each gate score is passed through a sigmoid to produce a gate value in `(0, 1)`:

```
gates        = sigmoid(gate_scores)
pruned_weight = weight * gates          # broadcast over in_features
output        = x @ pruned_weight.T + bias
```

Gradients flow through both `weight` and `gate_scores`, so both are jointly optimised by the same backward pass.

### Sparsity Loss (L1)

An L1 penalty is added over all gate values across all layers:

```
SparsityLoss = Σ sigmoid(gate_scores)          # sum over all layers
TotalLoss    = CrossEntropyLoss + λ × SparsityLoss
```

---

## Why L1 Encourages Sparsity

The L1 penalty penalises the **absolute value** of each gate uniformly, regardless of its current magnitude. This creates a constant gradient pulling every gate toward zero — unlike L2, which applies a proportionally smaller gradient as values shrink and therefore rarely reaches true zero.

In practice, gates that carry little useful signal for classification get driven all the way to zero (pruned), while gates that are genuinely informative resist the penalty because the classification loss pushes back. The result is a sparse, binary-like gate distribution rather than a uniform shrinkage of all gates.

---

## Training Setup

| Setting | Value |
|---|---|
| Dataset | CIFAR-10 (50k train / 10k test) |
| Architecture | Flatten → PrunableLinear(3072→512) → ReLU → PrunableLinear(512→10) |
| Optimizer | Adam (`lr=1e-3`) |
| Loss | CrossEntropy + λ × L1 gate penalty |
| Epochs | 3 (configurable) |
| Device | CUDA if available, else CPU |

---

## Results

| λ (Lambda) | Test Accuracy | Gate Sparsity |
|---|---|---|
| `1e-5` | __%  | __% |
| `1e-4` | __%  | __% |
| `1e-3` | __%  | __% |

> _Fill in after running `self_pruning_nn.py`_

---

## Observations

- **Higher λ → higher sparsity, lower accuracy.** A stronger penalty drives more gates to zero, but may suppress weights that still carry useful signal.
- **Lower λ → near-dense network.** The classification loss dominates and most gates remain open.
- **Sweet spot around `1e-4`** typically yields a meaningful sparsity gain with a modest accuracy trade-off — though the optimal value is dataset and architecture dependent.
- Gate distributions shift from uniform/spread (low λ) to bimodal near 0 and 1 (high λ), resembling hard binary masks.

---

## Visualization

After training, gate values from all layers are collected and plotted as histograms — one per λ value — saved to `gates.png`.

![Gate Distribution](gates.png)

The red dashed line marks the pruning threshold (`1e-2`). Gates to the left of this line are considered pruned. As λ increases, the left spike grows taller, indicating more aggressive pruning.

---

## How to Run

**Install dependencies:**
```bash
pip install torch torchvision matplotlib
```

**Run experiments:**
```bash
python self_pruning_nn.py
```

CIFAR-10 will be downloaded automatically on first run. The script trains three independent models (one per λ), prints a summary table, and saves `gates.png`.

---

## File Structure

```
self-pruning-nn/
  ├── self_pruning_nn.py    # main script
  ├── README.md             # with real results filled in
  ├── requirements.txt      # torch, torchvision, matplotlib, numpy
  ├── .gitignore            # excludes data/, __pycache__/
  └── outputs/
        └── gates.png        # committed — renders in README
```
