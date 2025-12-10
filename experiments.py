# experiments.py
#
# This script shows how to run multiple experiments using:
#   • Your custom optimizers: AdamW, Lion, AdamDAdapted
#   • Your model architectures: MLP, CNN, ResNet (tiny)
#   • Your datasets: Fashion-MNIST, CIFAR-10
#
# you can read this file to understand the experiment structure.


import torch
import torch.nn.functional as F

from models import make_model
from AdamW import AdamW
from Lion import Lion
from AdamDAdapted import AdamDAdapted

from datasets.fashion_mnist import get_dataloaders as fashion_loaders
from datasets.cifar10 import get_dataloaders as cifar_loaders


# ----------------------------------------------------------------------
# AVAILABLE MODELS (via make_model):
#
#   arch="mlp"     → A simple multilayer perceptron.
#                    Best for small datasets or fast sanity checks.
#
#   arch="cnn"     → A small convolutional network.
#                    Suitable for Fashion-MNIST and CIFAR-10.
#                    Supports BatchNorm (--use_batchnorm) and LayerNorm.
#
#   arch="resnet"  → A tiny ResNet-style model with skip connections.
#                    Good for studying normalization, depth, and optimizer effects.
#
# How to choose:
#   • Use MLP when you want very fast experiments.
#   • Use CNN when comparing optimizers on image datasets.
#   • Use ResNet when evaluating robustness, stability, or skip-connection effects.
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# AVAILABLE DATASETS:
#
#   dataset="fashion"
#       → Loads Fashion-MNIST (28×28 grayscale).
#         Small, CPU-friendly, good for optimization studies.
#
#   dataset="cifar10"
#       → Loads CIFAR-10 (32×32 RGB images).
#         Harder than Fashion-MNIST, still small enough for CPU.
#
# Choose Fashion for quick runs, CIFAR10 for more realistic experiments.
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# AVAILABLE OPTIMIZERS:
#
#   optimizer="adamw"
#       → Standard decoupled weight decay Adam.
#         Stable, well-studied, strong baseline.
#
#   optimizer="lion"
#       → Sign-based optimizer from Symbolic Discovery of Optimization Algorithms.
#         Often converges sharply early, sensitive to learning rate.
#
#   optimizer="adam_dadapted"
#       → D-Adapted Adam (automatically adjusts global step size).
#         Often stable even without tuned learning rates.
#
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# HYPERPARAMETERS:
#
# Learning rate (lr):
#   • AdamW:      between 1e-3 and 3e-4 common for small CNNs
#   • Lion:       smaller, ~1e-4 to 3e-5
#   • D-Adapted:  ignores LR in theory (can be omitted)
#
# Weight decay:
#   • AdamW benefits from 0.01 or 0.001
#   • Lion commonly uses 0 or very small values
#   • D-Adapted:  often keep at 0
#
# Normalization:
#   • use_batchnorm=True for CNN/ResNet on CIFAR-10
#   • use_layernorm=True if testing normalization effects
#
# ----------------------------------------------------------------------


def get_device() -> torch.device:
    """Return 'mps' if available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dataloaders(dataset: str, batch_size: int):
    """Select dataset loader based on name."""
    dataset = dataset.lower()
    if dataset == "fashion":
        return fashion_loaders(batch_size=batch_size)
    elif dataset == "cifar10":
        return cifar_loaders(batch_size=batch_size)
    else:
        raise ValueError(f"Unknown dataset {dataset}")


def get_optimizer(name: str, params, lr=1e-3, weight_decay=0.0, beta1=0.9, beta2=0.999):
    """Return optimizer instance by name."""
    name = name.lower()
    betas = (beta1, beta2)

    if name == "adamw":
        return AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)

    if name == "lion":
        return Lion(params, lr=lr, betas=betas, weight_decay=weight_decay)

    if name in ("adam_dadapted", "adam-dadapted", "dadaptadam"):
        return AdamDAdapted(params, betas=betas)

    raise ValueError(f"Unknown optimizer {name}")


def train_one_epoch(model, optimizer, dataloader, device):
    """Run one training epoch and return loss/accuracy."""
    model.train()
    total, correct, running_loss = 0, 0, 0.0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        preds = model(x)
        loss = F.cross_entropy(preds, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        total += y.size(0)
        correct += preds.argmax(dim=1).eq(y).sum().item()

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate on test set."""
    model.eval()
    total, correct, running_loss = 0, 0, 0.0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        preds = model(x)
        loss = F.cross_entropy(preds, y)

        running_loss += loss.item() * x.size(0)
        total += y.size(0)
        correct += preds.argmax(dim=1).eq(y).sum().item()

    return running_loss / total, correct / total


def run_experiment(dataset, arch, optimizer_name, epochs=3, batch_size=64, lr=1e-3):
    """
    Runs one experiment:
      - loads dataset
      - builds model
      - chooses optimizer
      - trains for several epochs
      - prints metrics
    """
    device = get_device()
    train_loader, test_loader = get_dataloaders(dataset, batch_size)

    model = make_model(
        arch=arch,
        dataset=dataset,
        use_batchnorm=True,     # configurable
        use_layernorm=False     # configurable
    ).to(device)

    optimizer = get_optimizer(
        optimizer_name,
        params=model.parameters(),
        lr=lr,
        weight_decay=0.01 if optimizer_name == "adamw" else 0.0,
        beta1=0.9,
        beta2=0.999,
    )

    print(f"\n=== Running experiment: {optimizer_name} on {arch} ({dataset}) ===")
    print(f"lr={lr}, epochs={epochs}")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, optimizer, train_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f}, acc={train_acc:.3f} | "
              f"test_loss={test_loss:.4f}, acc={test_acc:.3f}")


# ----------------------------------------------------------------------
# FINAL SECTION:
#
# Run 6 experiments:
#   • 3 optimizers: AdamW, Lion, AdamDAdapted
#   • 2 models: CNN, ResNet
#   • Dataset: Fashion-MNIST
#
# This gives:
#   AdamW   × CNN
#   AdamW   × ResNet
#   Lion    × CNN
#   Lion    × ResNet
#   DAdapt  × CNN
#   DAdapt  × ResNet
#
# These six runs together give you a great starting point for comparing:
#   • Stability
#   • Sensitivity to learning rate
#   • Interaction with architecture (skip connections vs. CNN)
# ----------------------------------------------------------------------


if __name__ == "__main__":

    experiments = [
        ("fashion", "cnn",    "adamw",         1e-3),
        ("fashion", "resnet", "adamw",         1e-3),
        ("fashion", "cnn",    "lion",          1e-4),
        ("fashion", "resnet", "lion",          1e-4),
        ("fashion", "cnn",    "adam_dadapted", 1e-3),  # lr ignored in theory
        ("fashion", "resnet", "adam_dadapted", 1e-3),
    ]

    for dataset, arch, opt, lr in experiments:
        run_experiment(
            dataset=dataset,
            arch=arch,
            optimizer_name=opt,
            epochs=3,
            batch_size=128,
            lr=lr
        )
