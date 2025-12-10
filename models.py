# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """
    Simple MLP for Fashion-MNIST (1x28x28) or CIFAR-10 (3x32x32) after flattening.
    """

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 512, num_layers: int = 3):
        super().__init__()
        layers = []
        dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            dim = hidden_dim
        layers.append(nn.Linear(dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.net(x)


class SmallCNN(nn.Module):
    """
    Small CNN with optional BatchNorm or LayerNorm.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        use_batchnorm: bool = True,
        use_layernorm: bool = False,
    ):
        super().__init__()
        assert not (use_batchnorm and use_layernorm), "Choose BatchNorm OR LayerNorm, not both."

        def conv_block(in_c, out_c, kernel_size=3, stride=1, padding=1):
            layers: list[nn.Module] = []
            layers.append(
                nn.Conv2d(in_c, out_c, kernel_size, stride, padding, bias=not use_batchnorm)
            )
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            return nn.Sequential(*layers)


        self.features = nn.Sequential(
            conv_block(in_channels, 64),
            nn.MaxPool2d(2),
            conv_block(64, 128),
            nn.MaxPool2d(2),
            conv_block(128, 256),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.use_layernorm = use_layernorm
        if use_layernorm:
            self.layernorm = nn.LayerNorm(256)

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        if self.use_layernorm:
            x = self.layernorm(x)
        return self.classifier(x)


class ResidualBlock(nn.Module):
    """
    Basic residual block with optional BatchNorm.
    """

    def __init__(self, channels: int, use_batchnorm: bool = True):
        super().__init__()
        layers = []
        layers.append(nn.Conv2d(channels, channels, 3, padding=1, bias=not use_batchnorm))
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(channels, channels, 3, padding=1, bias=not use_batchnorm))
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(channels))
        self.block = nn.Sequential(*layers)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        out = out + x  # skip connection
        return self.relu(out)


class SmallResNet(nn.Module):
    """
    Tiny ResNet-like model to test skip connections and BatchNorm on CIFAR/Fashion.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        width: int = 64,
        num_blocks: int = 3,
        use_batchnorm: bool = True,
    ):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, stride=1, padding=1, bias=not use_batchnorm),
            nn.BatchNorm2d(width) if use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True),
        )

        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResidualBlock(width, use_batchnorm=use_batchnorm))
        self.blocks = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def make_model(
    arch: str,
    dataset: str,
    use_batchnorm: bool = True,
    use_layernorm: bool = False,
) -> nn.Module:
    """
    Factory to create a model given architecture and dataset name.
    """
    dataset = dataset.lower()
    arch = arch.lower()

    if dataset == "fashion":
        in_channels = 1
        input_dim = 28 * 28
        num_classes = 10
    elif dataset == "cifar10":
        in_channels = 3
        input_dim = 32 * 32 * 3
        num_classes = 10
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    if arch == "mlp":
        return MLP(input_dim=input_dim, num_classes=num_classes)
    elif arch == "cnn":
        return SmallCNN(
            in_channels=in_channels,
            num_classes=num_classes,
            use_batchnorm=use_batchnorm,
            use_layernorm=use_layernorm,
        )
    elif arch == "resnet":
        return SmallResNet(
            in_channels=in_channels,
            num_classes=num_classes,
            width=64,
            num_blocks=3,
            use_batchnorm=use_batchnorm,
        )
    else:
        raise ValueError(f"Unknown architecture: {arch}")
