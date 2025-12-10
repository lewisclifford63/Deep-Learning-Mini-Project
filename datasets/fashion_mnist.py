# datasets/fashion_mnist.py
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloaders(batch_size=64, root="data"):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),   # mean/std for grayscale
    ])

    train_dataset = datasets.FashionMNIST(
        root=root, train=True, download=True, transform=transform
    )
    test_dataset = datasets.FashionMNIST(
        root=root, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
