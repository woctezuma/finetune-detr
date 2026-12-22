import subprocess
import sys
from pathlib import Path

from .sources import DETR_R50_URL

CLASS_HEAD_KEYS = ("class_embed.weight", "class_embed.bias")


def remove_class_head(checkpoint):
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise ValueError("Expected a DETR checkpoint containing a model state dictionary")
    missing = [key for key in CLASS_HEAD_KEYS if key not in checkpoint["model"]]
    if missing:
        raise ValueError(f"Checkpoint is missing class-head keys: {', '.join(missing)}")
    result = checkpoint.copy()
    result["model"] = checkpoint["model"].copy()
    for key in CLASS_HEAD_KEYS:
        result["model"].pop(key)
    return result


def prepare_checkpoint(output, url=DETR_R50_URL):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("Prepare a checkpoint with the 'train' dependencies installed") from error
    checkpoint = torch.hub.load_state_dict_from_url(
        url,
        map_location="cpu",
        check_hash=True,
    )
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(remove_class_head(checkpoint), output)
    return output


def prepare_detectron2_checkpoint(source_dir, output, url=DETR_R50_URL):
    source_dir = Path(source_dir).resolve()
    converter = source_dir / "d2" / "converter.py"
    if not converter.is_file():
        raise RuntimeError(f"DETR converter not found at {converter}; run bootstrap first")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(converter),
            "--source_model",
            url,
            "--output_model",
            str(output),
        ],
        cwd=source_dir,
        check=True,
    )
    return output
