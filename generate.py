from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torchvision.utils import save_image

from gan_starter.models import Generator
from gan_starter.utils import ensure_dir, get_device, load_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate images from a trained DCGAN checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint.")
    parser.add_argument("--num-images", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-file", default="generated.png")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    checkpoint = load_checkpoint(Path(args.checkpoint), map_location=device)
    saved_args = checkpoint.get("args", {})

    latent_dim = int(saved_args.get("latent_dim", 100))
    ngf = int(saved_args.get("ngf", 64))
    channels = int(checkpoint.get("channels", 3))

    net_g = Generator(latent_dim=latent_dim, ngf=ngf, channels=channels).to(device)
    net_g.load_state_dict(checkpoint["generator_state"])
    net_g.eval()

    all_images = []
    remaining = args.num_images
    with torch.no_grad():
        while remaining > 0:
            current_batch = min(args.batch_size, remaining)
            noise = torch.randn(current_batch, latent_dim, 1, 1, device=device)
            fake_images = net_g(noise).cpu()
            all_images.append(fake_images)
            remaining -= current_batch

    output = torch.cat(all_images, dim=0)
    out_file = Path(args.out_file)
    if out_file.parent != Path("."):
        ensure_dir(out_file.parent)

    nrow = max(1, int(math.sqrt(args.num_images)))
    save_image(output, out_file, nrow=nrow, normalize=True, value_range=(-1, 1))
    print(f"Saved {args.num_images} images to {out_file.resolve()}")


if __name__ == "__main__":
    main()

