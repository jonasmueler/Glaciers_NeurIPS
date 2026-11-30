"""Command line: ``glaciers download|preprocess|train|evaluate``.

Layout under the data root::

    raw/                          one .npz per downloaded scene
    processed/<reg>/<split>.npz         NDSI stack, period dates, index table
    processed/<reg>/<split>_report.json periods, interpolated/dropped/skipped scenes, split sizes
    runs/<reg>/<split>/<model>/seed<k>/ best.pt and metrics.json of a trained model
    runs/<reg>/<split>/persistence/     metrics.json of the persistence baseline

``<reg>`` is the registration setting (``none`` or ``ecc``), so the variants never
overwrite each other.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import wandb

from glaciers.baselines import persistence
from glaciers.config import Config, load_config
from glaciers.data import GlacierSequences, load_stack, save_stack
from glaciers.download import download, read_scenes
from glaciers.evaluate import evaluate, resolve_device
from glaciers.models import build_model
from glaciers.preprocess import GREEN_IDX, SWIR16_IDX, period_starts, preprocess
from glaciers.seed import set_seed
from glaciers.sequences import sequence_index
from glaciers.splits import SplitIndices, paper_split, split_summary, temporal_split
from glaciers.train import train

logger = logging.getLogger(__name__)

SPLITS = ("temporal", "paper")
MODELS = ("sa_lstm", "lstm", "convlstm", "persistence")


def _processed(cfg: Config, root: Path) -> Path:
    """Returns the folder for processed stacks of the configured registration.

    Args:
        cfg: Configuration.
        root: Data root.

    Returns:
        ``root/processed/<registration>``.
    """
    return root / "processed" / cfg.preprocess.registration


def _runs(cfg: Config, root: Path) -> Path:
    """Returns the folder for runs of the configured registration.

    Args:
        cfg: Configuration.
        root: Data root.

    Returns:
        ``root/runs/<registration>``.
    """
    return root / "runs" / cfg.preprocess.registration


def _template_idx(cfg: Config, dates: Sequence[np.datetime64]) -> tuple[list[int], str]:
    """Picks the scenes that form the registration template of the temporal split.

    Only scenes dated before the first test period are used, so the test
    period cannot shape the preprocessing of the training data.

    Args:
        cfg: Configuration.
        dates: Dates of the downloaded scenes, in order.

    Returns:
        Positions of the template scenes and the start of the first test period.

    Raises:
        ValueError: If there are too few periods for the test set.
    """
    starts = period_starts(cfg.data.years, cfg.preprocess.period_months)
    filled = [
        i
        for i, start in enumerate(starts)
        if any(
            start <= d < (starts[i + 1] if i + 1 < len(starts) else np.datetime64("9999-01-01"))
            for d in dates
        )
    ]
    kept = starts[filled[0] : filled[-1] + 1]
    if len(kept) <= cfg.split.n_test_scenes:
        raise ValueError(f"{len(kept)} periods, but {cfg.split.n_test_scenes} test scenes")
    test_start = kept[-cfg.split.n_test_scenes]
    idx = [i for i, d in enumerate(dates) if d < test_start]
    return idx, str(test_start)


def _split(cfg: Config, name: str, n_scenes: int, index: np.ndarray) -> SplitIndices:
    """Builds the requested split of the index table.

    Args:
        cfg: Configuration.
        name: ``temporal`` or ``paper``.
        n_scenes: Number of scenes in the stack.
        index: Index table.

    Returns:
        The split.
    """
    if name == "temporal":
        return temporal_split(
            index,
            n_scenes=n_scenes,
            n_test_scenes=cfg.split.n_test_scenes,
            window=cfg.sequences.window,
            size=cfg.sequences.patch_size,
            val_col_start=cfg.split.val_col_start,
        )
    return paper_split(index, cfg.seed, cfg.split.paper_test_frac, cfg.split.paper_val_frac)


def cmd_download(cfg: Config, root: Path) -> None:
    """Downloads the scenes into ``root/raw``.

    Args:
        cfg: Configuration.
        root: Data root.
    """
    n = download(cfg.data, root / "raw")
    logger.info("%d scenes written", n)


def cmd_preprocess(cfg: Config, root: Path, split: str) -> None:
    """Builds the NDSI stack, the index table and the report for one split.

    Args:
        cfg: Configuration.
        root: Data root.
        split: ``temporal`` or ``paper``.

    Raises:
        ValueError: If the band order is not the expected one, or the test
            periods moved because registration emptied an edge period.
    """
    if cfg.data.bands[GREEN_IDX] != "green" or cfg.data.bands[SWIR16_IDX] != "swir16":
        raise ValueError(f"bands {GREEN_IDX} and {SWIR16_IDX} must be green and swir16")
    scenes = read_scenes(root / "raw")
    dates = [s.date for s in scenes]
    template, test_start = (None, None)
    if split == "temporal" and cfg.preprocess.registration == "ecc":
        template, test_start = _template_idx(cfg, dates)
    stack, periods, report = preprocess(scenes, cfg.preprocess, cfg.data.years, template)
    if test_start is None and split == "temporal":
        test_start = str(periods[-cfg.split.n_test_scenes])
    elif test_start is not None and str(periods[-cfg.split.n_test_scenes]) != test_start:
        raise ValueError("registration changed the periods; the template would see test scenes")
    seq = cfg.sequences
    index = sequence_index(len(stack), stack.shape[1:], seq.patch_size, seq.stride, seq.window)
    save_stack(_processed(cfg, root) / f"{split}.npz", stack, periods, index)
    summary = split_summary(_split(cfg, split, len(stack), index), index, seq.window)
    out = {
        **dataclasses.asdict(report),
        "n_raw_scenes": len(scenes),
        "n_periods": len(stack),
        "registration": cfg.preprocess.registration,
        "template_scenes": None
        if cfg.preprocess.registration == "none"
        else (len(scenes) if template is None else len(template)),
        "test_start": test_start,
        "split": summary,
    }
    (_processed(cfg, root) / f"{split}_report.json").write_text(json.dumps(out, indent=2))
    logger.info("stack %s, split %s", stack.shape, summary)


def _datasets(
    cfg: Config, root: Path, split: str
) -> tuple[GlacierSequences, GlacierSequences, GlacierSequences]:
    """Loads the stack of a split and builds its three datasets.

    Args:
        cfg: Configuration.
        root: Data root.
        split: ``temporal`` or ``paper``.

    Returns:
        Training, validation and test datasets.
    """
    stack, _, index = load_stack(_processed(cfg, root) / f"{split}.npz")
    parts = _split(cfg, split, len(stack), index)
    seq = cfg.sequences
    return tuple(  # type: ignore[return-value]
        GlacierSequences(stack, index, rows, seq.patch_size, seq.window)
        for rows in (parts.train, parts.val, parts.test)
    )


def _wandb_run(
    cfg: Config, name: str, split: str, model: str, seed: int
) -> wandb.sdk.wandb_run.Run:
    """Starts a W&B run in the configured project and group.

    Args:
        cfg: Configuration.
        name: Run name.
        split: Split name, stored in the run config.
        model: Model name, stored in the run config.
        seed: Seed, stored in the run config.

    Returns:
        The run.
    """
    return wandb.init(
        project=cfg.wandb.project,
        group=cfg.wandb.group,
        mode=cfg.wandb.mode,
        name=name,
        config={
            **dataclasses.asdict(cfg),
            "split_name": split,
            "model_name": model,
            "run_seed": seed,
        },
        reinit="finish_previous",
    )


def cmd_train(cfg: Config, root: Path, split: str, seed: int, model_name: str) -> None:
    """Trains a model, evaluates its best checkpoint on the test set and logs both.

    Args:
        cfg: Configuration.
        root: Data root.
        split: ``temporal`` or ``paper``.
        seed: Seed for weights and batch order.
        model_name: Model to train.
    """
    set_seed(seed)
    train_ds, val_ds, test_ds = _datasets(cfg, root, split)
    model_cfg = dataclasses.replace(cfg.model, name=model_name)
    model = build_model(model_cfg)
    out_dir = _runs(cfg, root) / split / model_name / f"seed{seed}"
    run = _wandb_run(
        cfg, f"{cfg.preprocess.registration}-{split}-{model_name}-s{seed}", split, model_name, seed
    )
    best = train(model, train_ds, val_ds, cfg.train, run, out_dir)
    device = resolve_device(cfg.train.device)
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    model.to(device).eval()
    metrics = evaluate(lambda x: model(x), test_ds, cfg.train.batch_size, device)
    metrics.update({"n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds)})
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    run.log({"test_mse": metrics["mse"], "test_mae": metrics["mae"]})
    run.finish()
    logger.info("test %s", metrics)


def cmd_evaluate(
    cfg: Config, root: Path, split: str, model_name: str, checkpoint: Path | None, seed: int
) -> None:
    """Evaluates the persistence baseline or a trained checkpoint on the test set.

    Args:
        cfg: Configuration.
        root: Data root.
        split: ``temporal`` or ``paper``.
        model_name: Model name or ``persistence``.
        checkpoint: Checkpoint of a trained model; ignored for ``persistence``.
        seed: Seed of the trained model, used for the output folder.

    Raises:
        ValueError: If a trained model is evaluated without a checkpoint.
    """
    _, _, test_ds = _datasets(cfg, root, split)
    device = resolve_device(cfg.train.device)
    if model_name == "persistence":
        out_dir = _runs(cfg, root) / split / "persistence"
        predict = persistence
    else:
        if checkpoint is None:
            raise ValueError("--checkpoint is required for a trained model")
        model = build_model(dataclasses.replace(cfg.model, name=model_name)).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        model.eval()
        out_dir = _runs(cfg, root) / split / model_name / f"seed{seed}"

        def predict(x: torch.Tensor) -> torch.Tensor:
            return model(x)

    metrics = evaluate(predict, test_ds, cfg.train.batch_size, device)
    metrics["n_test"] = len(test_ds)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    run = _wandb_run(
        cfg, f"{cfg.preprocess.registration}-{split}-{model_name}-eval", split, model_name, seed
    )
    run.log({"test_mse": metrics["mse"], "test_mae": metrics["mae"]})
    run.finish()
    logger.info("test %s", metrics)


def _parser() -> argparse.ArgumentParser:
    """Builds the argument parser.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(prog="glaciers", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("download", "download Landsat-8 scenes"),
        ("preprocess", "build the NDSI stack and index for a split"),
        ("train", "train a model and evaluate it on the test set"),
        ("evaluate", "evaluate the persistence baseline or a checkpoint"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--data-root", type=Path, required=True)
        if name != "download":
            p.add_argument("--split", choices=SPLITS, default="temporal")
        if name in ("train", "evaluate"):
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--model", choices=MODELS, default=None)
        if name == "evaluate":
            p.add_argument("--checkpoint", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs one command.

    Args:
        argv: Arguments; ``sys.argv[1:]`` if None.

    Returns:
        Exit code 0 on success.
    """
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_config(args.config)
    root = args.data_root
    if args.command == "download":
        cmd_download(cfg, root)
    elif args.command == "preprocess":
        cmd_preprocess(cfg, root, args.split)
    elif args.command == "train":
        model = args.model or cfg.model.name
        if model == "persistence":
            raise SystemExit("persistence has no weights to train; use evaluate")
        cmd_train(cfg, root, args.split, args.seed, model)
    else:
        model = args.model or cfg.model.name
        cmd_evaluate(cfg, root, args.split, model, args.checkpoint, args.seed)
    return 0
