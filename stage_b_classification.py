import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


def load_classification_data(
    batch_size=64,
    train_size=50000,
    val_size=10000,
    random_state=42
):
    """
    Load Fashion-MNIST and create train, validation,
    and test DataLoaders.

    Returns:
        train_loader
        val_loader
        test_loader
        class_names
    """

    transform = transforms.ToTensor()

    train_full = datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_set = datasets.FashionMNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    # Split training data into train and validation sets
    train_set, val_set = random_split(
        train_full,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(random_state)
    )

    # Shuffle training data only
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False
    )

    class_names = train_full.classes

    return (
        train_loader,
        val_loader,
        test_loader,
        class_names
    )


def build_classifier(hidden_dim=128):
    """
    Build a small MLP classifier for Fashion-MNIST.

    The final layer returns raw logits.
    No softmax is applied because CrossEntropyLoss
    handles that internally.
    """

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 10)
    )

    return model