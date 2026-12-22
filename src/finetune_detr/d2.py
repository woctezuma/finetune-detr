import hashlib
import importlib
import json
from dataclasses import replace
from pathlib import Path

from .config import validate_config, write_config
from .data import validate_coco_dataset
from .runtime import source_context


def _validate_dataset(config):
    report = validate_coco_dataset(config.coco_path)
    category_ids = [category["id"] for category in report["categories"]]
    expected = list(range(1, config.num_classes + 1))
    if category_ids != expected:
        raise ValueError(
            "The Detectron2 backend requires contiguous one-based category IDs; "
            f"expected {expected}, got {category_ids}"
        )
    return report


def _ensure_pillow_compatibility():
    image = importlib.import_module("PIL.Image")
    for legacy, current in {
        "ANTIALIAS": "LANCZOS",
        "CUBIC": "BICUBIC",
        "LINEAR": "BILINEAR",
    }.items():
        if not hasattr(image, legacy):
            setattr(image, legacy, getattr(image, current))


def _build_cfg(config, dataset_names, class_names):
    _ensure_pillow_compatibility()
    detectron2_config = importlib.import_module("detectron2.config")
    dataset_catalog = importlib.import_module("detectron2.data").DatasetCatalog
    metadata_catalog = importlib.import_module("detectron2.data").MetadataCatalog
    register_coco_instances = importlib.import_module(
        "detectron2.data.datasets"
    ).register_coco_instances
    add_detr_config = importlib.import_module("d2.detr").add_detr_config
    digest = hashlib.sha256(str(config.coco_path).encode()).hexdigest()[:12]
    for split, (image_dir_name, annotation_name) in {
        "train": ("train2017", "custom_train.json"),
        "val": ("val2017", "custom_val.json"),
    }.items():
        name = f"finetune_detr_{split}_{digest}"
        if name not in dataset_catalog.list():
            register_coco_instances(
                name,
                {},
                str(config.coco_path / "annotations" / annotation_name),
                str(config.coco_path / image_dir_name),
            )
        metadata_catalog.get(name).set(thing_classes=class_names)
        dataset_names[split] = name
    cfg = detectron2_config.get_cfg()
    add_detr_config(cfg)
    cfg.merge_from_file(str(config.detr_source / config.config_file))
    cfg.DATASETS.TRAIN = (dataset_names["train"],)
    cfg.DATASETS.TEST = (dataset_names["val"],)
    cfg.DATALOADER.NUM_WORKERS = config.num_workers
    cfg.SOLVER.IMS_PER_BATCH = config.batch_size
    cfg.SOLVER.BASE_LR = config.base_lr
    cfg.SOLVER.MAX_ITER = config.max_iter
    cfg.MODEL.WEIGHTS = str(config.weights)
    cfg.MODEL.DEVICE = config.device
    cfg.MODEL.DETR.NUM_CLASSES = config.num_classes
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = config.num_classes
    cfg.OUTPUT_DIR = str(config.output_dir)
    cfg.SEED = config.seed
    return cfg


def run(config, checkpoint=None, eval_only=False):
    if checkpoint is not None:
        config = replace(config, weights=Path(checkpoint).resolve())
    config = validate_config(config)
    report = _validate_dataset(config)
    if not (config.detr_source / "d2" / "train_net.py").is_file():
        raise RuntimeError(
            f"Pinned upstream DETR source not found at {config.detr_source}; "
            "run the bootstrap command first"
        )
    if not (config.detr_source / config.config_file).is_file():
        raise ValueError(f"Detectron2 config does not exist: {config.detr_source / config.config_file}")
    if not config.weights.is_file():
        raise ValueError(f"Model weights do not exist: {config.weights}")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_config(config, config.output_dir / "config.json")
    with source_context(config.detr_source):
        dataset_names = {}
        class_names = [category["name"] for category in report["categories"]]
        cfg = _build_cfg(config, dataset_names, class_names)
        trainer_module = importlib.import_module("d2.train_net")
        if not eval_only:
            trainer = trainer_module.Trainer(cfg)
            trainer.resume_or_load(resume=config.resume)
            trainer.train()
            return {"output_dir": config.output_dir, "checkpoint": config.output_dir / "model_final.pth"}
        model = trainer_module.Trainer.build_model(cfg)
        checkpointer = importlib.import_module("detectron2.checkpoint").DetectionCheckpointer(
            model,
            save_dir=str(config.output_dir),
        )
        checkpointer.resume_or_load(str(config.weights), resume=False)
        data = importlib.import_module("detectron2.data")
        evaluation = importlib.import_module("detectron2.evaluation")
        loader = data.build_detection_test_loader(cfg, dataset_names["val"])
        evaluator = evaluation.COCOEvaluator(
            dataset_names["val"],
            cfg,
            False,
            output_dir=str(config.output_dir / "eval"),
        )
        metrics = evaluation.inference_on_dataset(model, loader, evaluator)
        with (config.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
        return {"output_dir": config.output_dir, "metrics": metrics}
