"""Command line interface: `uv run aerial {train,sample,large,kid} --help`."""

from __future__ import annotations

import argparse
import dataclasses

import torch

from .config import TrainConfig, config_from_dict


def _add_config_flags(parser: argparse.ArgumentParser) -> None:
    """One flag per TrainConfig field. Defaults are suppressed so that we can tell which
    flags were passed explicitly (those override the config stored in a checkpoint)."""
    defaults = TrainConfig()
    for field in dataclasses.fields(TrainConfig):
        flag = "--" + field.name.replace("_", "-")
        default = getattr(defaults, field.name)
        if isinstance(default, bool):
            parser.add_argument(
                flag,
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
                help=f"(default: {default})",
            )
        else:
            parser.add_argument(
                flag,
                type=type(default),
                default=argparse.SUPPRESS,
                help=f"(default: {default})",
                metavar=field.type.upper() if isinstance(field.type, str) else None,
            )


def _sampling_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True, help="last.pt or ema_*.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--sample-steps", type=int, default=None, help="diffusion only: number of Euler steps"
    )
    parser.add_argument(
        "--guidance-scale", type=float, default=None, help="diffusion only: CFG scale"
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=None,
        help="diffusion only: sample images larger than this in overlapping tiles of this "
        "size (default: the training patch size; 0: the whole image at once, which needs "
        "far more GPU memory)",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="aerial", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train a GAN or diffusion model")
    train_parser.add_argument("--resume", help="path to a last.pt checkpoint to continue from")
    _add_config_flags(train_parser)

    sample_parser = commands.add_parser("sample", help="grid of generated vs real patches")
    _sampling_flags(sample_parser)
    sample_parser.add_argument("--n", type=int, default=8)
    sample_parser.add_argument("--size", type=int, default=None, help="defaults to patch size")
    sample_parser.add_argument("--naip-dir", default=None)
    sample_parser.add_argument("--out", default="generated")

    large_parser = commands.add_parser(
        "large",
        help="generate a large image from the labels of a window of a real scene, "
        "or from a label map image of your own",
    )
    _sampling_flags(large_parser)
    source = large_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene", help="path to a NAIP .tif: use the labels of a window of it")
    source.add_argument(
        "--label-map",
        help="path to a label map image: an RGB image painted with the class colors, "
        "or a single-band image of class indices (see the README)",
    )
    large_parser.add_argument("--row", type=int, help="--scene only: top of the window (0)")
    large_parser.add_argument("--col", type=int, help="--scene only: left of the window (0)")
    large_parser.add_argument("--size", type=int, help="--scene only: window size (1024)")
    large_parser.add_argument("--n", type=int, default=1)
    large_parser.add_argument("--out", default="generated")

    kid_parser = commands.add_parser(
        "kid", help="Kernel Inception Distance (needs --extra metrics)"
    )
    _sampling_flags(kid_parser)
    kid_parser.add_argument("--n", type=int, default=1000)
    kid_parser.add_argument("--batch-size", type=int, default=16)
    kid_parser.add_argument("--naip-dir", default=None)

    args = vars(parser.parse_args(argv))
    command = args.pop("command")

    if command == "train":
        from .train import train

        resume = args.pop("resume")
        if resume:
            stored = torch.load(resume, map_location="cpu", weights_only=False)["config"]
            cfg = config_from_dict({**stored, **args})
        else:
            cfg = TrainConfig(**args)
        train(cfg, resume=resume)
    elif command == "sample":
        from .sample import sample_patches

        sample_patches(**args)
    elif command == "large":
        from .sample import sample_from_label_map, sample_large

        window = {k: args.pop(k) for k in ("row", "col", "size")}
        window = {k: v for k, v in window.items() if v is not None}
        scene = args.pop("scene")
        if scene is None:
            if window:
                parser.error("--row, --col and --size apply to --scene only")
            sample_from_label_map(**args)
        else:
            args.pop("label_map")
            sample_large(scene=scene, **window, **args)
    elif command == "kid":
        from .sample import kid

        kid(**args)


if __name__ == "__main__":
    main()
