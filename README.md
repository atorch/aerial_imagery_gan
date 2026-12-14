# aerial_imagery_gan

Generative models for aerial imagery: a label-conditional **GAN** (SPADE-style) and a
small **diffusion** model (rectified flow), trained on 4-band
[NAIP](https://www.fsa.usda.gov/programs-and-services/aerial-photography/imagery-programs/naip-imagery/)
scenes (R, G, B, NIR).

Both models can optionally be conditioned on per-pixel label maps (CDL land cover
classes, roads, buildings). With labels you get "paint a map, get an aerial photo":
give the model the label map of a real area, or one you painted yourself, and it
produces a matching image, at sizes much larger than the patches it was trained on.

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync                    # creates .venv with the versions pinned in uv.lock
uv sync --extra metrics    # optional: also installs the KID metric (torchmetrics)
```

The environment takes about 5.5 GB of disk, most of it PyTorch and its CUDA libraries.

On Linux, PyTorch comes from the CUDA 11.8 wheel index (see `[tool.uv.sources]`
in `pyproject.toml`). CUDA 11.8 is the newest CUDA that runs on NVIDIA driver 470,
and those wheels still support Pascal GPUs like the Quadro P2000. If you upgrade
the driver to 535 or later, you can switch the index to `cu126`.

Check that the GPU is visible:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Data layout

```
naip/                    m_4209141_sw_15_1_20170908.tif, ...   (4 bands, uint8)
cdl_annotations/         same filenames: Cropland Data Layer codes        (optional)
road_annotations/        same filenames: 1 = road                         (optional)
building_annotations/    same filenames: 1 = building                     (optional)
```

Label rasters must have the same width and height as their NAIP scene. The label
classes, their codes, and their priority (which class wins when a road crosses a
forest pixel, for example) are defined in `src/aerial_imagery_gan/config.py`. With
`--labels auto` (the default), the models condition on labels only if every scene
has all three label rasters. `naip_scenes.txt` lists the scenes used in earlier
experiments.

All scenes are loaded into RAM as uint8: about 250 MB per scene, including labels.

## Training

```bash
uv run aerial train --model gan
uv run aerial train --model diffusion
uv run aerial train --help          # every hyperparameter is a flag
```

The defaults (128×128 patches, batch size 8, float32) are sized for a 4 GB Pascal
GPU. Mixed precision and `torch.compile` are left out on purpose: Pascal GPUs have
no tensor cores, and Triton (which `torch.compile` uses) needs a newer GPU.

Measured on a Quadro P2000 (4 GB), with the 17 scenes in `naip/`:

| | GAN | diffusion |
|---|---|---|
| Training speed | 1.1–1.2 steps/s (about 4,300 steps/hour) | about 1 step/s (3,500 steps/hour) |
| Peak GPU memory (PyTorch, while training) | about 3 GiB | about 3 GiB |
| `checkpoints/last.pt` | 200 MB | 305 MB |
| Each `checkpoints/ema_*.pt` | 33 MB | 76 MB |

Reading the scenes takes under a minute, and training uses about 6.5 GB of RAM. The
200,000 steps that `--steps` defaults to would take two days or more, but you don't
have to wait that long: sample grids appear every 1,000 steps (about 15 minutes) and
checkpoints every 5,000 steps (70 to 85 minutes). A 200,000 step run writes 40 `ema_*.pt` files: 1.3 GB for
the GAN, 3 GB for diffusion. The peak memory leaves little room on a 4 GB card, so
close other programs that use the GPU (`nvidia-smi` lists them) before training.

Each run writes to `runs/<model>_<timestamp>/`:

* `samples/0001000.png` and so on: the same fixed real patches every time. Rows,
  from top to bottom:
  1. the label map (if labels are used)
  2. the real RGB image
  3. two generated RGB images, from two noise seeds
  4. the real image as NIR-R-G false color (vegetation shows up red)
  5. a generated image as NIR-R-G false color

  With labels, generated and real images in the same column share a label map.
* `losses.csv` and `losses.png`
* `checkpoints/last.pt` (full state, for resuming) and `checkpoints/ema_*.pt`
  (generator weights only, for sampling)

Press Ctrl-C to stop training: the run saves `checkpoints/last.pt` at the current
step before it exits. Resume it, or a run that crashed, from its `last.pt` (flags you
pass override the stored config, and `--steps` is the total number of steps, so it can
extend a finished run):

```bash
uv run aerial train --resume runs/gan_20261105_120000/checkpoints/last.pt --steps 300000
```

If you run out of GPU memory, lower `--batch-size`, `--gan-channels` /
`--unet-channels`, or `--patch-size`.

### What to expect

* **GAN:** sharp images early, but training is an adversarial game. Watch the
  sample grids, not the losses. `d_real` should stay above `d_fake`. If
  `d_real` - `d_fake` grows very large and the samples stop improving or
  degrade, the discriminator is winning: lower `--lr-discriminator`.
* **Diffusion:** the loss is an honest MSE and decreases slowly. Samples start
  blurry or noisy and sharpen over tens of thousands of steps. It is slower per
  step and much slower to sample (`--sample-steps` network evaluations per image,
  twice that with guidance). It is usually more reliable than a GAN in the end.

Training is slow on a laptop GPU. Plan for overnight runs, and check the it/s in
the progress bar to estimate how long a run will take.

## Generating images

```bash
# Grid of generated vs real patches
uv run aerial sample --checkpoint runs/<run>/checkpoints/last.pt --n 8

# A large image from the label map of a 1024x1024 window of a real scene
uv run aerial large --checkpoint runs/<run>/checkpoints/last.pt \
    --scene naip/m_4209141_sw_15_1_20170908.tif --row 2000 --col 2000 --size 1024 --n 3

# Kernel Inception Distance on RGB patches (lower is better).
# Compare checkpoints with the same --n and --seed.
uv run aerial kid --checkpoint runs/<run>/checkpoints/last.pt --n 1000
```

For the diffusion model, `--guidance-scale` (default 2) trades diversity for
adherence to the labels, and `--sample-steps` (default 50) trades speed for quality.

The GAN generates a large image in one pass, in a few seconds. On a 4 GB GPU it can
go up to about 1024×1024 pixels; larger sizes run out of GPU memory.

The diffusion model generates images larger than its training patches in overlapping
tiles of the training patch size, blended at every sampling step, so GPU memory
stays at about 1.5 GiB at any image size. It is slow: a 1024×1024 image takes about 7
minutes on the P2000 (about 3.5 with `--sample-steps 25`). `--tile-size` sets the
tile size: larger tiles give the model more context than it saw in training, and
`--tile-size 0` samples the whole image at once, which needs more than 4 GB of GPU
memory at 1024×1024.

### From a label map of your own

`--label-map` replaces `--scene`: the model follows a label map image that you made,
with roads, water, buildings and fields wherever you put them. The model must have
been trained with labels.

```bash
uv run aerial large --checkpoint runs/<run>/checkpoints/last.pt --label-map my_map.png --n 3
```

One pixel of the label map becomes one pixel of the generated image, at the
resolution of the NAIP scenes. The map can have any width and height. Two formats
are accepted:

* **Color image** (an RGB PNG, for example), painted with the class colors below.
  Colors that are close to a class color (from anti-aliased brushes or JPEG
  compression) count as that class. The `labels.png` that `aerial large --scene`
  writes uses these colors, so an easy way to start is to generate from a real
  scene and then edit its `labels.png` in a paint program.
* **Single band** (a grayscale PNG or a 1-band GeoTIFF), where each pixel value is a
  class index.

| Index | Class | Color |
|------:|-------|-------|
| 0 | other | `#3c281e` (60, 40, 30) |
| 1 | buildings | `#dc1e1e` (220, 30, 30) |
| 2 | roads | `#fafafa` (250, 250, 250) |
| 3 | cdl_water | `#285adc` (40, 90, 220) |
| 4 | cdl_developed | `#969696` (150, 150, 150) |
| 5 | cdl_forest | `#14641e` (20, 100, 30) |
| 6 | cdl_pasture | `#96d25a` (150, 210, 90) |
| 7 | cdl_corn_soy | `#e6c83c` (230, 200, 60) |

The classes and colors are defined in `src/aerial_imagery_gan/config.py`.
Training and `--label-map` both print this table, with the share of pixels in each
class.

The output goes to `generated/<label map name>/`: `labels.png` (the map as the model
read it, after colors were snapped to class colors) and `generated_<seed>.png` plus a
NIR false color version for each of the `--n` images. The model learned from real
label maps, so maps that resemble them (thin roads, fields with straight edges)
will give more realistic images than arbitrary shapes.

## Tests

```bash
uv run pytest
```

These are fast CPU smoke tests on small synthetic GeoTIFFs, so they need no real data.

## History

The first version (2020, TensorFlow 2.3) used an unconditional U-Net generator fed
with full-resolution noise and a DCGAN-style discriminator. The images were never
convincing. Real NAIP patches:

![Sample NAIP patch 0](examples/real_image_0.png)
![Sample NAIP patch 1](examples/real_image_1.png)

Generated images (unconditional), which looked vaguely like forest or pasture at best:

![Generated image](examples/generated_image_noise_1_epoch_44.png)
![Generated image](examples/generated_image_noise_0_epoch_197.png)

A later experiment (PR #1) conditioned the generator on CDL, road and building
labels, which helped a lot at the 128×128 training size:

![Generator output 0](generator_output/generated_image_noise_0_epoch_384.png)
![Generator output 1](generator_output/generated_image_noise_1_epoch_384.png)

But large images generated by the fully convolutional generator broke down into blobs:

![Generator large output](generator_output/large_image_epoch_384.png)

The current version is a rewrite in PyTorch. Its GAN keeps the label conditioning
but uses a SPADE generator, a multi-scale PatchGAN discriminator with spectral norm,
hinge plus feature-matching losses, and an EMA of the generator. It also adds a
diffusion model as a second approach.
