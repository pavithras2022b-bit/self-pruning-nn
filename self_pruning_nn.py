"""
Self-Pruning Neural Network on CIFAR-10 using PyTorch
======================================================
Implements a feedforward network with custom PrunableLinear layers.
Gate scores learn to suppress unnecessary weights (sparsity via L1 penalty).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# ─────────────────────────────────────────────
# 1. Custom Prunable Linear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A fully-connected layer with per-neuron soft gates.

    For each output neuron j:
        gate_j   = sigmoid(gate_score_j)          # in (0, 1)
        w_pruned = weight * gate                  # broadcast over in_features
        output   = x @ w_pruned.T + bias

    Gradients flow through both `weight` and `gate_scores`, so both
    are jointly optimised: the classification loss sharpens weights,
    the sparsity loss drives gates toward 0.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Learnable weight matrix  (out_features × in_features)
        self.weight      = nn.Parameter(torch.empty(out_features, in_features))
        # Learnable bias           (out_features,)
        self.bias        = nn.Parameter(torch.zeros(out_features))
        # One gate score per output neuron
        self.gate_scores = nn.Parameter(torch.zeros(out_features))

        # Kaiming initialisation keeps activations stable at the start
        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gates ∈ (0, 1)  shape: (out_features,)
        gates = torch.sigmoid(self.gate_scores)

        # Scale each row of the weight matrix by its gate value
        # gates.unsqueeze(1) → (out_features, 1), broadcasts over in_features
        pruned_weights = self.weight * gates.unsqueeze(1)

        # Standard affine transform
        return x @ pruned_weights.t() + self.bias

    def get_gates(self) -> torch.Tensor:
        """Return current gate values (detached from graph)."""
        return torch.sigmoid(self.gate_scores).detach()


# ─────────────────────────────────────────────
# 2. Feedforward Network for CIFAR-10
# ─────────────────────────────────────────────

class PrunableNet(nn.Module):
    """
    Architecture:
        Flatten  →  PrunableLinear(3072 → 512)  →  ReLU
                 →  PrunableLinear(512  → 10)
    """

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1     = PrunableLinear(3 * 32 * 32, 512)   # CIFAR-10: 3×32×32 input
        self.relu    = nn.ReLU()
        self.fc2     = PrunableLinear(512, 10)             # 10 classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

    def sparsity_loss(self) -> torch.Tensor:
        """L1 penalty: sum of all gate values across every PrunableLinear layer."""
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total = total + torch.sigmoid(module.gate_scores).sum()
        return total

    def all_gates(self) -> torch.Tensor:
        """Concatenate gate values from all layers (for analysis / plotting)."""
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates())
        return torch.cat(gates)


# ─────────────────────────────────────────────
# 3. Data Loaders (CIFAR-10)
# ─────────────────────────────────────────────

def get_loaders(batch_size: int = 256):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),   # CIFAR-10 channel means
                             (0.2470, 0.2435, 0.2616)),   # CIFAR-10 channel stds
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="C:/Users/shanm/cifar10_data", train=True,  download=True, transform=transform)
    test_set  = torchvision.datasets.CIFAR10(
        root="C:/Users/shanm/cifar10_data", train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = torch.utils.data.DataLoader(
        test_set,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader


# ─────────────────────────────────────────────
# 4. Training Loop
# ─────────────────────────────────────────────

def train(model, loader, optimizer, criterion, lam: float, device):
    model.train()
    running_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        logits = model(images)

        # Total loss = classification loss + λ × sparsity loss
        cls_loss     = criterion(logits, labels)
        sparse_loss  = model.sparsity_loss()
        loss         = cls_loss + lam * sparse_loss

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(loader)


# ─────────────────────────────────────────────
# 5. Evaluation
# ─────────────────────────────────────────────

def evaluate(model, loader, device):
    """Returns (accuracy %, sparsity %)."""
    model.eval()
    correct = total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds   = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    accuracy = 100.0 * correct / total

    # Sparsity: fraction of gates below threshold
    gates    = model.all_gates().cpu().numpy()
    sparsity = 100.0 * (gates < 1e-2).sum() / len(gates)

    return accuracy, sparsity


# ─────────────────────────────────────────────
# 6. Gate Distribution Plot
# ─────────────────────────────────────────────

def plot_gate_distributions(all_results: dict, save_path: str = "gates.png"):
    """
    One histogram per lambda value, saved as a single figure.
    all_results: { lam_value: gates_numpy_array, ... }
    """
    n   = len(all_results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, (lam, gates) in zip(axes, all_results.items()):
        ax.hist(gates, bins=50, color="#4C72B0", edgecolor="white", linewidth=0.4)
        ax.set_title(f"λ = {lam:.0e}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Gate value", fontsize=11)
        ax.set_ylabel("Count",       fontsize=11)
        ax.axvline(x=1e-2, color="red", linestyle="--", linewidth=1.2,
                   label="Prune threshold (1e-2)")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Gate Value Distributions — Self-Pruning Network",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[INFO] Gate distribution plot saved → {save_path}")


# ─────────────────────────────────────────────
# 7. Main: Experiment Runner
# ─────────────────────────────────────────────

def run_experiment(lam: float, train_loader, test_loader,
                   device, epochs: int = 3):
    print(f"\n{'='*55}")
    print(f"  Experiment  |  λ = {lam:.1e}  |  epochs = {epochs}")
    print(f"{'='*55}")

    model     = PrunableNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, epochs + 1):
        avg_loss = train(model, train_loader, optimizer, criterion, lam, device)
        print(f"  Epoch {epoch}/{epochs}  |  Avg Loss: {avg_loss:.4f}")

    accuracy, sparsity = evaluate(model, test_loader, device)
    gates_np = model.all_gates().cpu().numpy()

    print(f"\n  ✓ Test Accuracy : {accuracy:.2f}%")
    print(f"  ✓ Gate Sparsity : {sparsity:.2f}%  (gates < 1e-2)")

    return {"accuracy": accuracy, "sparsity": sparsity, "gates": gates_np}


def main():
    # ── Device ──────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # ── Data ────────────────────────────────────
    train_loader, test_loader = get_loaders(batch_size=256)

    # ── Lambda values to sweep ──────────────────
    lambda_values = [1e-5, 1e-4, 1e-3]
    EPOCHS        = 3          # increase for better accuracy

    # ── Run experiments ─────────────────────────
    results      = {}   # { lam: {accuracy, sparsity, gates} }
    gate_data    = {}   # { lam: gates_numpy } — for plotting

    for lam in lambda_values:
        result         = run_experiment(lam, train_loader, test_loader, device, EPOCHS)
        results[lam]   = result
        gate_data[lam] = result["gates"]

    # ── Summary table ───────────────────────────
    print(f"\n\n{'─'*50}")
    print(f"  {'Lambda':<12}  {'Accuracy':>12}  {'Sparsity':>12}")
    print(f"{'─'*50}")
    for lam, r in results.items():
        print(f"  {lam:<12.1e}  {r['accuracy']:>11.2f}%  {r['sparsity']:>11.2f}%")
    print(f"{'─'*50}")

    # ── Gate distribution plot ───────────────────
    plot_gate_distributions(gate_data, save_path="gates.png")


if __name__ == "__main__":
    main()
