from __future__ import annotations

from pathlib import Path
from typing import Tuple

from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def _to_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def build_dataloader(
    dataset_name: str,
    data_root: str,
    batch_size: int,
    image_size: int,
    num_workers: int,
    image_folder: str | None = None,
) -> Tuple[DataLoader, int]:
    dataset_name = dataset_name.lower()
    root = Path(data_root)

    if dataset_name == "cifar10":
        channels = 3
        transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        dataset = datasets.CIFAR10(root=root, download=True, transform=transform)
    elif dataset_name == "mnist":
        channels = 1
        transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )
        dataset = datasets.MNIST(root=root, download=True, transform=transform)
    elif dataset_name == "imagefolder":
        if not image_folder:
            raise ValueError("`--image-folder` is required when dataset=imagefolder.")
        channels = 3
        transform = transforms.Compose(
            [
                transforms.Lambda(_to_rgb),
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        dataset = datasets.ImageFolder(root=image_folder, transform=transform)
    else:
        raise ValueError("dataset must be one of: cifar10, mnist, imagefolder")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    return dataloader, channels

