# datasets/cifar10.py
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloaders(batch_size=64, root="data"):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),   # CIFAR-10 mean
            (0.2023, 0.1994, 0.2010)    # CIFAR-10 std
        ),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010)
        ),
    ])

    train_dataset = datasets.CIFAR10(
        root=root, train=True, download=True, transform=transform_train
    )
    test_dataset = datasets.CIFAR10(
        root=root, train=False, download=True, transform=transform_test
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
