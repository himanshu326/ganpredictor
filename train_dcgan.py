from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image
from tqdm import tqdm

from gan_starter.data import build_dataloader
from gan_starter.models import Discriminator, Generator, weights_init
from gan_starter.utils import ensure_dir, get_device, load_checkpoint, save_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DCGAN model.")
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "mnist", "imagefolder"])
    parser.add_argument("--data-root", default="data", help="Download/cache location for torchvision datasets.")
    parser.add_argument("--image-folder", default=None, help="Path for dataset=imagefolder.")
    parser.add_argument("--out-dir", default="runs/dcgan", help="Output folder for images/checkpoints.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--ngf", type=int, default=64, help="Generator feature maps.")
    parser.add_argument("--ndf", type=int, default=64, help="Discriminator feature maps.")
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--sample-interval", type=int, default=250)
    parser.add_argument("--checkpoint-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", default=None, help="Path to a checkpoint to resume from.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    dataloader, channels = build_dataloader(
        dataset_name=args.dataset,
        data_root=args.data_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        image_folder=args.image_folder,
    )

    net_g = Generator(latent_dim=args.latent_dim, ngf=args.ngf, channels=channels).to(device)
    net_d = Discriminator(ndf=args.ndf, channels=channels).to(device)
    net_g.apply(weights_init)
    net_d.apply(weights_init)

    criterion = nn.BCELoss()
    optimizer_d = optim.Adam(net_d.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    optimizer_g = optim.Adam(net_g.parameters(), lr=args.lr, betas=(args.beta1, 0.999))

    run_dir = Path(args.out_dir)
    image_dir = run_dir / "images"
    checkpoint_dir = run_dir / "checkpoints"
    ensure_dir(image_dir)
    ensure_dir(checkpoint_dir)

    start_epoch = 1
    global_step = 0
    fixed_noise = torch.randn(64, args.latent_dim, 1, 1, device=device)

    if args.resume:
        checkpoint = load_checkpoint(Path(args.resume), map_location=device)
        net_g.load_state_dict(checkpoint["generator_state"])
        net_d.load_state_dict(checkpoint["discriminator_state"])
        optimizer_g.load_state_dict(checkpoint["optimizer_g_state"])
        optimizer_d.load_state_dict(checkpoint["optimizer_d_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        if "fixed_noise" in checkpoint:
            fixed_noise = checkpoint["fixed_noise"].to(device)

    if start_epoch > args.epochs:
        raise ValueError(
            f"Resume checkpoint epoch is {start_epoch - 1}, which is > requested --epochs ({args.epochs})."
        )

    print(f"Training on {device} | dataset={args.dataset} | channels={channels}")
    print(f"Outputs: {run_dir.resolve()}")

    for epoch in range(start_epoch, args.epochs + 1):
        progress = tqdm(
            enumerate(dataloader, start=1),
            total=len(dataloader),
            desc=f"Epoch {epoch}/{args.epochs}",
        )
        for _, (real_images, _) in progress:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            real_labels = torch.full((batch_size,), 1.0, device=device)
            fake_labels = torch.full((batch_size,), 0.0, device=device)

            net_d.zero_grad(set_to_none=True)
            output_real = net_d(real_images)
            loss_real = criterion(output_real, real_labels)
            loss_real.backward()

            noise = torch.randn(batch_size, args.latent_dim, 1, 1, device=device)
            fake_images = net_g(noise)
            output_fake = net_d(fake_images.detach())
            loss_fake = criterion(output_fake, fake_labels)
            loss_fake.backward()
            loss_d = loss_real + loss_fake
            optimizer_d.step()

            net_g.zero_grad(set_to_none=True)
            output_for_g = net_d(fake_images)
            loss_g = criterion(output_for_g, real_labels)
            loss_g.backward()
            optimizer_g.step()

            d_x = output_real.mean().item()
            d_g_z1 = output_fake.mean().item()
            d_g_z2 = output_for_g.mean().item()
            progress.set_postfix(
                loss_d=f"{loss_d.item():.4f}",
                loss_g=f"{loss_g.item():.4f}",
                d_x=f"{d_x:.4f}",
                d_g_z1=f"{d_g_z1:.4f}",
                d_g_z2=f"{d_g_z2:.4f}",
            )

            global_step += 1
            if global_step % args.sample_interval == 0:
                with torch.no_grad():
                    sample_batch = net_g(fixed_noise).cpu()
                save_image(
                    sample_batch,
                    image_dir / f"step_{global_step:07d}.png",
                    nrow=8,
                    normalize=True,
                    value_range=(-1, 1),
                )

        with torch.no_grad():
            epoch_samples = net_g(fixed_noise).cpu()
        save_image(
            epoch_samples,
            image_dir / f"epoch_{epoch:03d}.png",
            nrow=8,
            normalize=True,
            value_range=(-1, 1),
        )

        if epoch % args.checkpoint_interval == 0:
            checkpoint_payload = {
                "epoch": epoch,
                "global_step": global_step,
                "generator_state": net_g.state_dict(),
                "discriminator_state": net_d.state_dict(),
                "optimizer_g_state": optimizer_g.state_dict(),
                "optimizer_d_state": optimizer_d.state_dict(),
                "fixed_noise": fixed_noise.detach().cpu(),
                "channels": channels,
                "args": vars(args),
            }
            save_checkpoint(checkpoint_dir / f"epoch_{epoch:03d}.pt", checkpoint_payload)
            save_checkpoint(checkpoint_dir / "latest.pt", checkpoint_payload)

    print("Training complete.")


if __name__ == "__main__":
    main()

