import importlib
import sys
from dataclasses import replace
from pathlib import Path

from .config import validate_config, write_config
from .data import validate_coco_dataset
from .runtime import source_context


def build_arguments(config, eval_only=False):
    arguments = [
        "--dataset_file", "custom",
        "--coco_path", str(config.coco_path),
        "--output_dir", str(config.output_dir),
        "--num_classes", str(config.num_classes),
        "--epochs", str(config.epochs),
        "--batch_size", str(config.batch_size),
        "--num_workers", str(config.num_workers),
        "--device", str(config.device),
        "--seed", str(config.seed),
        "--lr", str(config.lr),
        "--lr_backbone", str(config.lr_backbone),
        "--weight_decay", str(config.weight_decay),
        "--lr_drop", str(config.lr_drop),
        "--clip_max_norm", str(config.clip_max_norm),
        "--backbone", config.backbone,
        "--enc_layers", str(config.enc_layers),
        "--dec_layers", str(config.dec_layers),
        "--dim_feedforward", str(config.dim_feedforward),
        "--hidden_dim", str(config.hidden_dim),
        "--dropout", str(config.dropout),
        "--nheads", str(config.nheads),
        "--num_queries", str(config.num_queries),
        "--eos_coef", str(config.eos_coef),
        "--bbox_loss_coef", str(config.bbox_loss_coef),
        "--giou_loss_coef", str(config.giou_loss_coef),
        "--set_cost_class", str(config.set_cost_class),
        "--set_cost_bbox", str(config.set_cost_bbox),
        "--set_cost_giou", str(config.set_cost_giou),
    ]
    if not config.aux_loss:
        arguments.append("--no_aux_loss")
    if config.resume:
        arguments.extend(["--resume", config.resume])
    if eval_only:
        arguments.append("--eval")
    return arguments


def _validate_dataset(config):
    report = validate_coco_dataset(config.coco_path)
    required = report["max_category_id"] + 1
    if config.num_classes != required:
        raise ValueError(
            f"num_classes is {config.num_classes}, but the dataset requires {required} "
            "(the highest category ID plus one)"
        )
    return report


def _small_transforms(config):
    import datasets.transforms as transforms

    def make_transforms(image_set):
        normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        resize = transforms.RandomResize([config.resize_min], max_size=config.resize_max)
        if image_set == "train":
            return transforms.Compose([transforms.RandomHorizontalFlip(), resize, normalize])
        if image_set == "val":
            return transforms.Compose([resize, normalize])
        raise ValueError(f"Unknown image set: {image_set}")

    return make_transforms


def run(config, checkpoint=None, eval_only=False, dry_run=False):
    if checkpoint is not None:
        config = replace(config, resume=str(Path(checkpoint).resolve()))
    if eval_only and not config.resume:
        raise ValueError("Evaluation requires a checkpoint")
    config = validate_config(config)
    report = _validate_dataset(config)
    arguments = build_arguments(config, eval_only=eval_only)
    main_path = config.detr_source / "main.py"
    if dry_run:
        return {
            "command": [sys.executable, str(main_path), *arguments],
            "dataset": report,
        }
    if not main_path.is_file():
        raise RuntimeError(
            f"Pinned DETR source not found at {config.detr_source}; run the bootstrap command first"
        )
    if config.resume and not config.resume.startswith(("https://", "http://")):
        if not Path(config.resume).is_file():
            raise ValueError(f"Checkpoint does not exist: {config.resume}")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_config(config, config.output_dir / "config.json")
    with source_context(config.detr_source):
        custom_dataset = importlib.import_module("datasets.custom")
        coco_dataset = importlib.import_module("datasets.coco")
        backbone = importlib.import_module("models.backbone")
        original_custom_transforms = custom_dataset.make_coco_transforms
        original_coco_transforms = coco_dataset.make_coco_transforms
        original_main_process = backbone.is_main_process
        try:
            if config.resize_min:
                make_transforms = _small_transforms(config)
                custom_dataset.make_coco_transforms = make_transforms
                coco_dataset.make_coco_transforms = make_transforms
            if not config.pretrained_backbone:
                backbone.is_main_process = lambda: False
            main_module = importlib.import_module("main")
            args = main_module.get_args_parser().parse_args(arguments)
            main_module.main(args)
        finally:
            custom_dataset.make_coco_transforms = original_custom_transforms
            coco_dataset.make_coco_transforms = original_coco_transforms
            backbone.is_main_process = original_main_process
    result = {
        "output_dir": config.output_dir,
        "dataset": report,
    }
    if eval_only:
        result["evaluation"] = config.output_dir / "eval.pth"
    else:
        result["checkpoint"] = config.output_dir / "checkpoint.pth"
    return result
