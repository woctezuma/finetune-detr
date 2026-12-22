import json
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import get_type_hints


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DETRConfig:
    coco_path: Path
    output_dir: Path
    detr_source: Path
    num_classes: int
    resume: str = ""
    epochs: int = 10
    batch_size: int = 2
    num_workers: int = 2
    device: str = "cuda"
    seed: int = 42
    lr: float = 0.0001
    lr_backbone: float = 0.00001
    weight_decay: float = 0.0001
    lr_drop: int = 200
    clip_max_norm: float = 0.1
    backbone: str = "resnet50"
    enc_layers: int = 6
    dec_layers: int = 6
    dim_feedforward: int = 2048
    hidden_dim: int = 256
    dropout: float = 0.1
    nheads: int = 8
    num_queries: int = 100
    aux_loss: bool = True
    pretrained_backbone: bool = True
    resize_min: int = 0
    resize_max: int = 0
    eos_coef: float = 0.1
    bbox_loss_coef: float = 5.0
    giou_loss_coef: float = 2.0
    set_cost_class: float = 1.0
    set_cost_bbox: float = 5.0
    set_cost_giou: float = 2.0


@dataclass(frozen=True)
class Detectron2Config:
    coco_path: Path
    output_dir: Path
    detr_source: Path
    weights: Path
    num_classes: int
    config_file: str = "d2/configs/detr_256_6_6_torchvision.yaml"
    max_iter: int = 300
    batch_size: int = 2
    base_lr: float = 0.00025
    num_workers: int = 2
    device: str = "cuda"
    seed: int = 42
    resume: bool = False


def _convert_value(name, value, hint, base_dir):
    if hint is Path:
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{name} must be a non-empty path")
        path = Path(value).expanduser()
        return (base_dir / path).resolve() if not path.is_absolute() else path.resolve()
    if hint is int:
        if type(value) is not int:
            raise ConfigError(f"{name} must be an integer")
        return value
    if hint is float:
        if type(value) not in (int, float):
            raise ConfigError(f"{name} must be a number")
        return float(value)
    if hint is bool:
        if type(value) is not bool:
            raise ConfigError(f"{name} must be a boolean")
        return value
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{name} must be a string")
        if name == "resume" and value and not value.startswith(("https://", "http://")):
            path = Path(value).expanduser()
            return str((base_dir / path).resolve() if not path.is_absolute() else path.resolve())
        return value
    raise ConfigError(f"Unsupported type for {name}: {hint}")


def validate_config(config):
    positive = ["num_classes", "batch_size"]
    if isinstance(config, DETRConfig):
        positive += [
            "epochs",
            "lr_drop",
            "enc_layers",
            "dec_layers",
            "dim_feedforward",
            "hidden_dim",
            "nheads",
            "num_queries",
        ]
    else:
        positive.append("max_iter")
    for name in positive:
        if getattr(config, name) <= 0:
            raise ConfigError(f"{name} must be greater than zero")
    if config.num_workers < 0:
        raise ConfigError("num_workers cannot be negative")
    if not config.device:
        raise ConfigError("device cannot be empty")
    if isinstance(config, DETRConfig):
        if config.hidden_dim % config.nheads:
            raise ConfigError("hidden_dim must be divisible by nheads")
        if config.lr <= 0 or config.lr_backbone < 0:
            raise ConfigError("lr must be positive and lr_backbone cannot be negative")
        if config.weight_decay < 0 or config.clip_max_norm < 0:
            raise ConfigError("weight_decay and clip_max_norm cannot be negative")
        if not 0 <= config.dropout < 1:
            raise ConfigError("dropout must be in [0, 1)")
        if bool(config.resize_min) != bool(config.resize_max):
            raise ConfigError("resize_min and resize_max must be set together")
        if config.resize_min < 0 or config.resize_max < 0:
            raise ConfigError("resize values cannot be negative")
        if config.resize_max and config.resize_max < config.resize_min:
            raise ConfigError("resize_max must be greater than or equal to resize_min")
    elif config.base_lr <= 0:
        raise ConfigError("base_lr must be greater than zero")
    return config


def load_config(path, config_type):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ConfigError("The config root must be a JSON object")
    config_fields = fields(config_type)
    known = {field.name for field in config_fields}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(f"Unknown config keys: {', '.join(unknown)}")
    hints = get_type_hints(config_type)
    values = {}
    for field in config_fields:
        if field.name not in raw:
            if field.default is MISSING and field.default_factory is MISSING:
                raise ConfigError(f"Missing required config key: {field.name}")
            continue
        values[field.name] = _convert_value(
            field.name,
            raw[field.name],
            hints[field.name],
            path.parent,
        )
    return validate_config(config_type(**values))


def config_dict(config):
    return json.loads(json.dumps(asdict(config), default=str))


def write_config(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config_dict(config), handle, indent=2, sort_keys=True)
        handle.write("\n")
