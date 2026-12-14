"""Fast CPU smoke tests on small synthetic GeoTIFFs (no real NAIP data needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from aerial_imagery_gan import data
from aerial_imagery_gan.cli import main
from aerial_imagery_gan.config import LABEL_CLASSES, N_LABEL_CHANNELS, TrainConfig
from aerial_imagery_gan.train import make_trainer

SIZE = 160


def write_raster(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = array if array.ndim == 3 else array[None]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[1],
        width=array.shape[2],
        count=array.shape[0],
        dtype=array.dtype,
        crs="EPSG:26915",
        transform=from_origin(500_000, 4_600_000, 1.0, 1.0),
    ) as dst:
        dst.write(array)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    for name in ["m_0000000_ne_15_1_20170101.tif", "m_0000001_sw_15_1_20170101.tif"]:
        image = rng.integers(0, 256, size=(4, SIZE, SIZE), dtype=np.uint8)
        image[:, :20, :] = 0  # a nodata strip along the top
        write_raster(tmp_path / "naip" / name, image)
        cdl = np.full((SIZE, SIZE), 141, dtype=np.uint8)  # forest
        cdl[:, SIZE // 2 :] = 176  # pasture
        write_raster(tmp_path / "cdl_annotations" / name, cdl)
        roads = np.zeros((SIZE, SIZE), dtype=np.uint8)
        roads[70:75, :] = 1
        write_raster(tmp_path / "road_annotations" / name, roads)
        buildings = np.zeros((SIZE, SIZE), dtype=np.uint8)
        buildings[100:110, 100:110] = 1
        write_raster(tmp_path / "building_annotations" / name, buildings)
    return tmp_path


def class_index(name: str) -> int:
    return 1 + [c.name for c in LABEL_CLASSES].index(name)


def test_class_map_priority(dataset: Path):
    path = data.find_naip_paths(dataset / "naip")[0]
    scene = data.load_scene(path, use_labels=True)
    assert scene.image.shape == (4, SIZE, SIZE)
    assert scene.labels[72, 10] == class_index("roads")  # road wins over forest
    assert scene.labels[105, 105] == class_index("buildings")  # building wins over pasture
    assert scene.labels[150, 10] == class_index("cdl_forest")
    assert scene.labels[150, 150] == class_index("cdl_pasture")


def test_labels_auto_detection(dataset: Path):
    paths = data.find_naip_paths(dataset / "naip")
    assert data.resolve_use_labels("auto", paths)
    assert not data.resolve_use_labels("off", paths)
    (dataset / "road_annotations" / paths[0].name).unlink()
    assert not data.resolve_use_labels("auto", paths)
    with pytest.raises(FileNotFoundError):
        data.resolve_use_labels("on", paths)


def test_patch_sampler_skips_nodata(dataset: Path):
    scenes = data.load_scenes(dataset / "naip", use_labels=True)
    sampler = data.PatchSampler(scenes, 32, augment=True, seed=0)
    images, labels = sampler.sample(16)
    assert images.shape == (16, 4, 32, 32) and images.dtype == np.uint8
    assert labels.shape == (16, 32, 32)
    assert ((images == 0).all(axis=1).mean(axis=(1, 2)) <= 0.01).all()
    onehot = data.labels_to_onehot(labels, "cpu")
    assert onehot.shape == (16, N_LABEL_CHANNELS, 32, 32)


def test_read_label_map_formats(tmp_path: Path):
    palette = data.label_palette()
    assert len({tuple(color) for color in palette}) == N_LABEL_CHANNELS, "class colors must differ"

    rng = np.random.default_rng(0)
    class_map = rng.integers(0, N_LABEL_CHANNELS, size=(30, 40), dtype=np.uint8)
    rgb = data.colorize_labels(class_map[None])[0]

    # Exact class colors, as in the labels.png files that `aerial large` writes
    Image.fromarray(rgb).save(tmp_path / "exact.png")
    assert np.array_equal(data.read_label_map(tmp_path / "exact.png"), class_map)

    # Colors a little off (anti-aliased brushes, JPEG) snap to the nearest class color
    soft = np.clip(rgb.astype(int) + rng.integers(-8, 9, size=rgb.shape), 0, 255)
    Image.fromarray(soft.astype(np.uint8)).save(tmp_path / "soft.png")
    assert np.array_equal(data.read_label_map(tmp_path / "soft.png"), class_map)

    write_raster(tmp_path / "rgb.tif", np.moveaxis(rgb, -1, 0))
    assert np.array_equal(data.read_label_map(tmp_path / "rgb.tif"), class_map)

    # Single band: class indices
    Image.fromarray(class_map).save(tmp_path / "indices.png")
    assert np.array_equal(data.read_label_map(tmp_path / "indices.png"), class_map)
    write_raster(tmp_path / "indices.tif", class_map)
    assert np.array_equal(data.read_label_map(tmp_path / "indices.tif"), class_map)

    bad = class_map.copy()
    bad[0, 0] = N_LABEL_CHANNELS
    Image.fromarray(bad).save(tmp_path / "bad.png")
    with pytest.raises(ValueError, match="class indices"):
        data.read_label_map(tmp_path / "bad.png")


TINY = {
    "batch_size": 2,
    "gan_channels": 32,
    "gan_z_channels": 8,
    "disc_channels": 8,
    "unet_channels": 16,
    "unet_channel_mults": "1,2,2",
    "sample_steps": 3,
    "device": "cpu",
}
TINY_FLAGS = [f"--{k.replace('_', '-')}={v}" for k, v in TINY.items()]


@pytest.mark.parametrize("model", ["gan", "diffusion"])
@pytest.mark.parametrize("use_labels", [True, False])
def test_train_step_and_generate(dataset: Path, model: str, use_labels: bool):
    import torch

    cfg = TrainConfig(model=model, patch_size=64, **TINY)
    trainer = make_trainer(cfg, use_labels, torch.device("cpu"))
    scenes = data.load_scenes(dataset / "naip", use_labels)
    images, labels = data.PatchSampler(scenes, 64).sample(2)
    real, onehot = data.batch_to_tensors(images, labels, torch.device("cpu"))
    for _ in range(2):
        losses = trainer.train_step(real, onehot)
    assert all(np.isfinite(v) for v in losses.values())

    # Fully convolutional: generate at a larger size than the training patches
    big_labels = (
        data.labels_to_onehot(scenes[0].labels[None, :128, :128], "cpu") if use_labels else None
    )
    a = trainer.generate(big_labels, 1, 128, 128, seed=3)
    b = trainer.generate(big_labels, 1, 128, 128, seed=3)
    assert a.shape == (1, 4, 128, 128)
    assert a.min() >= -1 and a.max() <= 1
    assert torch.equal(a, b), "same seed should give the same image"


@pytest.mark.parametrize("model", ["gan", "diffusion"])
def test_cli_train_resume_sample(dataset: Path, model: str, monkeypatch):
    monkeypatch.chdir(dataset)
    common = ["--patch-size=64", "--log-every=1", "--sample-every=2", "--checkpoint-every=2"]
    main(["train", f"--model={model}", "--run-name=test", "--steps=4", *common, *TINY_FLAGS])

    run = dataset / "runs" / "test"
    assert (run / "samples" / "0000004.png").exists()
    assert (run / "losses.png").exists()
    assert (run / "checkpoints" / "ema_0000004.pt").exists()

    main(["train", "--resume", str(run / "checkpoints" / "last.pt"), "--steps=6"])
    assert (run / "checkpoints" / "ema_0000006.pt").exists()
    assert len((run / "losses.csv").read_text().strip().splitlines()) == 1 + 6

    main(
        [
            "sample",
            "--checkpoint",
            str(run / "checkpoints" / "ema_0000006.pt"),
            "--n=2",
            "--device=cpu",
        ]
    )
    assert (dataset / "generated" / "patches_seed0.png").exists()

    scene = data.find_naip_paths(dataset / "naip")[0]
    main(
        [
            "large",
            "--checkpoint",
            str(run / "checkpoints" / "last.pt"),
            "--scene",
            str(scene),
            "--size=128",
            "--device=cpu",
        ]
    )
    out = dataset / "generated" / f"{scene.stem}_r0_c0_s128"
    assert (out / "generated_0.png").exists() and (out / "labels.png").exists()

    # Feed that labels.png back in as a label map of our own
    checkpoint = str(run / "checkpoints" / "ema_0000006.pt")
    labels_png = out / "labels.png"
    main(
        [
            "large",
            "--checkpoint",
            checkpoint,
            "--label-map",
            str(labels_png),
            "--n=2",
            "--device=cpu",
        ]
    )
    round_trip = dataset / "generated" / "labels"
    assert np.array_equal(
        np.array(Image.open(round_trip / "labels.png")), np.array(Image.open(labels_png))
    )
    assert (round_trip / "generated_1.png").exists()

    # A hand-made map whose width and height are not multiples of 16
    painted = np.full((100, 90), class_index("cdl_forest"), dtype=np.uint8)
    painted[40:46, :] = class_index("roads")
    painted[60:, 50:] = class_index("cdl_water")
    Image.fromarray(data.colorize_labels(painted[None])[0]).save(dataset / "painted.png")
    main(["large", "--checkpoint", checkpoint, "--label-map", "painted.png", "--device=cpu"])
    generated = Image.open(dataset / "generated" / "painted" / "generated_0.png")
    assert generated.size == (90, 100)

    with pytest.raises(SystemExit):  # the window flags are for --scene only
        main(["large", "--checkpoint", checkpoint, "--label-map", "painted.png", "--row=8"])
    with pytest.raises(SystemExit):  # one of --scene and --label-map is required
        main(["large", "--checkpoint", checkpoint])


def test_label_map_needs_label_conditioned_model(dataset: Path, monkeypatch):
    monkeypatch.chdir(dataset)
    flags = ["--patch-size=64", "--sample-every=1", "--checkpoint-every=1", *TINY_FLAGS]
    main(["train", "--model=gan", "--labels=off", "--run-name=unconditional", "--steps=1", *flags])
    Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(dataset / "map.png")
    checkpoint = str(dataset / "runs" / "unconditional" / "checkpoints" / "last.pt")
    with pytest.raises(ValueError, match="without labels"):
        main(["large", "--checkpoint", checkpoint, "--label-map", "map.png", "--device=cpu"])


def test_patch_sampler_gives_up_on_empty_scenes(dataset: Path):
    scenes = data.load_scenes(dataset / "naip", use_labels=False)
    for scene in scenes:
        scene.image[:] = 0
    with pytest.raises(RuntimeError, match="nodata"):
        data.PatchSampler(scenes, 32).sample(1)


@pytest.mark.parametrize("model", ["gan", "diffusion"])
def test_resume_uses_configured_learning_rates(model: str):
    import torch

    trainer = make_trainer(TrainConfig(model=model, **TINY), False, torch.device("cpu"))
    state = trainer.state_dict()
    new_rates = {"lr_generator": 1e-5, "lr_discriminator": 2e-5, "lr_diffusion": 3e-5}
    resumed = make_trainer(
        TrainConfig(model=model, **TINY, **new_rates), False, torch.device("cpu")
    )
    resumed.load_state_dict(state)
    if model == "gan":
        assert resumed.opt_g.param_groups[0]["lr"] == 1e-5
        assert resumed.opt_d.param_groups[0]["lr"] == 2e-5
    else:
        assert resumed.opt.param_groups[0]["lr"] == 3e-5


def test_diffusion_tiled_sampling(dataset: Path):
    import torch

    from aerial_imagery_gan.diffusion import tile_starts

    assert tile_starts(1024, 128, 96) == [0, 96, 192, 288, 384, 480, 576, 672, 768, 864, 896]
    assert tile_starts(64, 128, 96) == [0]

    cfg = TrainConfig(model="diffusion", patch_size=32, **TINY)
    trainer = make_trainer(cfg, True, torch.device("cpu"))
    scenes = data.load_scenes(dataset / "naip", use_labels=True)
    labels = data.labels_to_onehot(scenes[0].labels[None, :64, :96], "cpu")

    # Blending: for a model that works pixel by pixel, tiles must add up to the same
    # velocity as the whole image (every pixel covered, weights normalized, labels
    # cropped along with the image)
    x = torch.randn(2, 4, 64, 96)
    labels2 = labels.expand(2, -1, -1, -1)
    t = torch.tensor(0.5)
    pixelwise = trainer._velocity
    trainer._velocity = lambda model, x, t, labels, scale: 2 * x + labels.argmax(1, keepdim=True)
    tiled = trainer._tiled_velocity(None, x, t, labels2, 2.0, tile=32)
    assert torch.allclose(tiled, 2 * x + labels2.argmax(1, keepdim=True), atol=1e-5)
    trainer._velocity = pixelwise

    a = trainer.generate(labels, 1, 64, 96, seed=1)  # tiles of the patch size, 32
    b = trainer.generate(labels, 1, 64, 96, seed=1)
    assert a.shape == (1, 4, 64, 96) and torch.isfinite(a).all()
    assert torch.equal(a, b), "same seed should give the same image"
    # One tile that covers the image is the same as no tiling
    whole = trainer.generate(labels, 1, 64, 96, seed=1, tile_size=0)
    assert torch.equal(trainer.generate(labels, 1, 64, 96, seed=1, tile_size=96), whole)
    with pytest.raises(ValueError, match="tile size"):
        trainer.generate(labels, 1, 64, 96, seed=1, tile_size=18)


def test_ctrl_c_saves_checkpoint(dataset: Path, monkeypatch):
    import torch

    from aerial_imagery_gan.gan import GANTrainer

    original = GANTrainer.train_step

    def interrupted_train_step(self, real, labels):
        if self.step == 3:
            raise KeyboardInterrupt
        return original(self, real, labels)

    monkeypatch.chdir(dataset)
    monkeypatch.setattr(GANTrainer, "train_step", interrupted_train_step)
    flags = ["--patch-size=64", "--log-every=1", "--checkpoint-every=100", *TINY_FLAGS]
    main(["train", "--model=gan", "--run-name=interrupted", "--steps=100", *flags])
    last = dataset / "runs" / "interrupted" / "checkpoints" / "last.pt"
    assert torch.load(last, weights_only=False)["step"] == 3

    # A loss row logged after the checkpoint (by a run killed before it could save)
    # is dropped on resume instead of being logged twice
    csv_path = dataset / "runs" / "interrupted" / "losses.csv"
    rows = csv_path.read_text().strip().splitlines()
    csv_path.write_text("\n".join(rows + [rows[-1].replace("3,", "4,", 1)]) + "\n")
    monkeypatch.setattr(GANTrainer, "train_step", original)
    main(["train", "--resume", str(last), "--steps=5"])
    steps = [line.split(",")[0] for line in csv_path.read_text().strip().splitlines()[1:]]
    assert steps == ["1", "2", "3", "4", "5"]
