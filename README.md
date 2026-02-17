# DCGAN Starter (PyTorch)

Small, clean starter project for training a GAN and generating samples.

## What is included

- `train_dcgan.py`: Train a DCGAN model.
- `generate.py`: Load a checkpoint and generate image samples.
- `gan_starter/models.py`: Generator/Discriminator model definitions.
- `gan_starter/data.py`: Dataset + transform + dataloader helpers.
- `gan_starter/utils.py`: Seed/device/checkpoint helpers.
- `setup.ps1`: One-command PowerShell environment setup.

## Quick start (Windows PowerShell)

1. Create environment and install dependencies:

```powershell
.\setup.ps1
```

For CPU-only PyTorch:

```powershell
.\setup.ps1 -CpuOnly
```

2. Activate virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Train:

```powershell
python train_dcgan.py --dataset cifar10 --epochs 20
```

4. Generate images from checkpoint:

```powershell
python generate.py --checkpoint runs/dcgan/checkpoints/epoch_020.pt --num-images 64 --out-file runs/dcgan/generated.png
```

## Train with your own images

Your folder should follow `ImageFolder` format:

```text
my_dataset/
  class_a/
    img1.jpg
    img2.jpg
  class_b/
    img3.jpg
```

Then run:

```powershell
python train_dcgan.py --dataset imagefolder --image-folder .\my_dataset --epochs 30
```

## Output files

- Sample images: `runs/dcgan/images/`
- Checkpoints: `runs/dcgan/checkpoints/`

## Useful options

- `--resume <path>`: Continue training from a checkpoint.
- `--device cpu|cuda|auto`: Force device selection.
- `--sample-interval <n>`: How often to save sample grids (steps).
- `--checkpoint-interval <n>`: Save checkpoint every `n` epochs.

