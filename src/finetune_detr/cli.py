import argparse
import json
from dataclasses import replace
from pathlib import Path

from . import d2, detr
from .checkpoint import prepare_checkpoint, prepare_detectron2_checkpoint
from .config import DETRConfig, Detectron2Config, load_config, validate_config
from .data import convert_via_dataset, validate_coco_dataset
from .sources import DETR_R50_URL, SOURCE_PINS, ensure_source


def _path(value):
    return Path(value).expanduser().resolve()


def _url_or_path(value):
    if value.startswith(("https://", "http://")):
        return value
    return str(_path(value))


def _detr_config(args):
    config = load_config(args.config, DETRConfig)
    overrides = {}
    for argument, field in {
        "coco_path": "coco_path",
        "output_dir": "output_dir",
        "source_dir": "detr_source",
    }.items():
        value = getattr(args, argument, None)
        if value is not None:
            overrides[field] = _path(value)
    for argument in ("device", "epochs", "num_classes", "resume"):
        value = getattr(args, argument, None)
        if value is not None:
            overrides[argument] = _url_or_path(value) if argument == "resume" else value
    return validate_config(replace(config, **overrides))


def _detectron2_config(args):
    config = load_config(args.config, Detectron2Config)
    overrides = {}
    for argument, field in {
        "coco_path": "coco_path",
        "output_dir": "output_dir",
        "source_dir": "detr_source",
        "weights": "weights",
    }.items():
        value = getattr(args, argument, None)
        if value is not None:
            overrides[field] = _path(value)
    for argument in ("device", "max_iter", "num_classes"):
        value = getattr(args, argument, None)
        if value is not None:
            overrides[argument] = value
    return validate_config(replace(config, **overrides))


def _comma_separated(value):
    items = [item.strip() for item in value.split(",")]
    if not items or any(not item for item in items):
        raise ValueError("Expected a comma-separated list of non-empty names")
    return items


def _bootstrap(args):
    names = args.source or ["detr"]
    return {
        name: ensure_source(name, args.workspace)
        for name in names
    }


def _convert(args):
    super_categories = (
        _comma_separated(args.super_categories)
        if args.super_categories
        else None
    )
    return convert_via_dataset(
        _path(args.input_dir),
        _path(args.output_dir),
        _comma_separated(args.categories),
        super_categories,
        args.first_class_index,
    )


def _validate_data(args):
    return validate_coco_dataset(_path(args.coco_path), args.num_classes)


def _prepare_checkpoint(args):
    return {"checkpoint": prepare_checkpoint(_path(args.output), args.url)}


def _prepare_detectron2_checkpoint(args):
    return {
        "checkpoint": prepare_detectron2_checkpoint(
            _path(args.source_dir),
            _path(args.output),
            args.url,
        )
    }


def _train_detr(args):
    return detr.run(_detr_config(args), dry_run=args.dry_run)


def _evaluate_detr(args):
    return detr.run(
        _detr_config(args),
        checkpoint=_path(args.checkpoint),
        eval_only=True,
        dry_run=args.dry_run,
    )


def _train_detectron2(args):
    return d2.run(_detectron2_config(args))


def _evaluate_detectron2(args):
    return d2.run(
        _detectron2_config(args),
        checkpoint=_path(args.checkpoint),
        eval_only=True,
    )


def build_parser():
    parser = argparse.ArgumentParser(prog="finetune-detr")
    subparsers = parser.add_subparsers(dest="command", required=True)

    bootstrap = subparsers.add_parser("bootstrap", help="Check out pinned source revisions")
    bootstrap.add_argument("--workspace", default=".cache")
    bootstrap.add_argument("--source", action="append", choices=sorted(SOURCE_PINS))
    bootstrap.set_defaults(handler=_bootstrap)

    convert = subparsers.add_parser("convert", help="Convert a VIA train/val dataset to COCO")
    convert.add_argument("--input-dir", required=True)
    convert.add_argument("--output-dir", required=True)
    convert.add_argument("--categories", required=True)
    convert.add_argument("--super-categories")
    convert.add_argument("--first-class-index", type=int, default=0)
    convert.set_defaults(handler=_convert)

    validate = subparsers.add_parser("validate-data", help="Validate a custom COCO dataset")
    validate.add_argument("--coco-path", required=True)
    validate.add_argument("--num-classes", type=int)
    validate.set_defaults(handler=_validate_data)

    checkpoint = subparsers.add_parser("prepare-checkpoint", help="Remove the pretrained DETR class head")
    checkpoint.add_argument("--output", required=True)
    checkpoint.add_argument("--url", default=DETR_R50_URL)
    checkpoint.set_defaults(handler=_prepare_checkpoint)

    d2_checkpoint = subparsers.add_parser(
        "prepare-detectron2-checkpoint",
        help="Convert pretrained DETR weights for Detectron2",
    )
    d2_checkpoint.add_argument("--source-dir", required=True)
    d2_checkpoint.add_argument("--output", required=True)
    d2_checkpoint.add_argument("--url", default=DETR_R50_URL)
    d2_checkpoint.set_defaults(handler=_prepare_detectron2_checkpoint)

    detr_overrides = argparse.ArgumentParser(add_help=False)
    detr_overrides.add_argument("--coco-path")
    detr_overrides.add_argument("--output-dir")
    detr_overrides.add_argument("--source-dir")
    detr_overrides.add_argument("--resume")
    detr_overrides.add_argument("--device")
    detr_overrides.add_argument("--epochs", type=int)
    detr_overrides.add_argument("--num-classes", type=int)

    train = subparsers.add_parser("train", parents=[detr_overrides], help="Fine-tune DETR")
    train.add_argument("--config", required=True)
    train.add_argument("--dry-run", action="store_true")
    train.set_defaults(handler=_train_detr)

    evaluate = subparsers.add_parser("evaluate", parents=[detr_overrides], help="Evaluate a DETR checkpoint")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--dry-run", action="store_true")
    evaluate.set_defaults(handler=_evaluate_detr)

    d2_overrides = argparse.ArgumentParser(add_help=False)
    d2_overrides.add_argument("--coco-path")
    d2_overrides.add_argument("--output-dir")
    d2_overrides.add_argument("--source-dir")
    d2_overrides.add_argument("--weights")
    d2_overrides.add_argument("--device")
    d2_overrides.add_argument("--max-iter", type=int)
    d2_overrides.add_argument("--num-classes", type=int)

    train_d2 = subparsers.add_parser(
        "train-detectron2",
        parents=[d2_overrides],
        help="Fine-tune DETR with Detectron2",
    )
    train_d2.add_argument("--config", required=True)
    train_d2.set_defaults(handler=_train_detectron2)

    evaluate_d2 = subparsers.add_parser(
        "evaluate-detectron2",
        parents=[d2_overrides],
        help="Evaluate a Detectron2 checkpoint",
    )
    evaluate_d2.add_argument("--config", required=True)
    evaluate_d2.add_argument("--checkpoint", required=True)
    evaluate_d2.set_defaults(handler=_evaluate_detectron2)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    if result is not None:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0
