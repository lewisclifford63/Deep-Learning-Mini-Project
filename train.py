# train.py
import argparse
import csv
import os
from datetime import datetime
from typing import Dict, Any, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import make_model
from AdamW import AdamW
from Lion import Lion
from AdamDAdapted import AdamDAdapted
from datasets.fashion_mnist import get_dataloaders as get_fashion_dataloaders
from datasets.cifar10 import get_dataloaders as get_cifar10_dataloaders


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def build_dataloaders(dataset: str, batch_size: int) -> tuple[DataLoader, DataLoader]:
    dataset = dataset.lower()
    if dataset == "fashion":
        return get_fashion_dataloaders(batch_size=batch_size)
    elif dataset == "cifar10":
        return get_cifar10_dataloaders(batch_size=batch_size)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def build_optimizer(
    name: str,
    params,
    lr: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
):
    name = name.lower()
    betas = (beta1, beta2)
    if name == "adamw":
        return AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)
    elif name == "lion":
        return Lion(params, lr=lr, betas=betas, weight_decay=weight_decay)
    elif name in ("adam_dadapted", "adam-dadapted", "dadaptadam"):
        return AdamDAdapted(params, betas=betas)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def train_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = F.cross_entropy(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total
    return {"loss": avg_loss, "accuracy": accuracy}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        loss = F.cross_entropy(outputs, targets)

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total
    return {"loss": avg_loss, "accuracy": accuracy}


def run_experiment(args: argparse.Namespace) -> None:
    device = get_device()
    print(f"Using device: {device}")

    train_loader, test_loader = build_dataloaders(args.dataset, args.batch_size)
    model = make_model(
        arch=args.arch,
        dataset=args.dataset,
        use_batchnorm=args.use_batchnorm,
        use_layernorm=args.use_layernorm,
    ).to(device)

    optimizer = build_optimizer(
        name=args.optimizer,
        params=model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
    )

    os.makedirs(args.output_dir, exist_ok=True)

    if args.run_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.run_name = f"{args.dataset}_{args.arch}_{args.optimizer}_lr{args.lr}_{timestamp}"

    csv_path = os.path.join(args.output_dir, f"{args.run_name}.csv")
    print(f"Logging to {csv_path}")

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "train_accuracy",
                "test_loss",
                "test_accuracy",
                "dataset",
                "arch",
                "optimizer",
                "lr",
                "weight_decay",
                "beta1",
                "beta2",
            ]
        )

        for epoch in range(1, args.epochs + 1):
            train_metrics = train_one_epoch(model, optimizer, train_loader, device)
            test_metrics = evaluate(model, test_loader, device)

            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_metrics['loss']:.4f}, "
                f"train_acc={train_metrics['accuracy']:.3f} | "
                f"test_loss={test_metrics['loss']:.4f}, "
                f"test_acc={test_metrics['accuracy']:.3f}"
            )

            writer.writerow(
                [
                    epoch,
                    train_metrics["loss"],
                    train_metrics["accuracy"],
                    test_metrics["loss"],
                    test_metrics["accuracy"],
                    args.dataset,
                    args.arch,
                    args.optimizer,
                    args.lr,
                    args.weight_decay,
                    args.beta1,
                    args.beta2,
                ]
            )
            f.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimizer comparison experiments")

    parser.add_argument("--dataset", type=str, default="fashion", choices=["fashion", "cifar10"])
    parser.add_argument("--arch", type=str, default="cnn", choices=["mlp", "cnn", "resnet"])
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "lion", "adam_dadapted"],
    )

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)

    parser.add_argument("--use_batchnorm", action="store_true")
    parser.add_argument("--use_layernorm", action="store_true")

    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--run_name", type=str, default=None)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args)
