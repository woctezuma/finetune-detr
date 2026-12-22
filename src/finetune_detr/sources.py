import subprocess
from dataclasses import dataclass
from pathlib import Path

DETR_R50_URL = "https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth"


@dataclass(frozen=True)
class SourcePin:
    url: str
    revision: str


SOURCE_PINS = {
    "detr": SourcePin(
        "https://github.com/woctezuma/detr.git",
        "e891373a8cab93d3719afb0acff28de94c6dc6a3",
    ),
    "detr-upstream": SourcePin(
        "https://github.com/facebookresearch/detr.git",
        "3af9fa878e73b6894ce3596450a8d9b89d918ca9",
    ),
    "detectron2": SourcePin(
        "https://github.com/facebookresearch/detectron2.git",
        "d4a5f28e01b2babbaba9f90198fb95f5c661cccd",
    ),
}


def source_revision(source_dir):
    return subprocess.check_output(
        ["git", "-C", str(source_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def ensure_source(name, workspace, pins=None):
    pins = SOURCE_PINS if pins is None else pins
    if name not in pins:
        raise ValueError(f"Unknown source {name!r}; choose from {', '.join(sorted(pins))}")
    pin = pins[name]
    workspace = Path(workspace).resolve()
    destination = workspace / name
    if destination.exists():
        if not (destination / ".git").exists():
            raise RuntimeError(f"{destination} exists but is not a Git checkout")
        actual = source_revision(destination)
        if actual != pin.revision:
            raise RuntimeError(
                f"{destination} is at {actual}, expected {pin.revision}; "
                "move it aside or choose an empty workspace"
            )
        return destination
    workspace.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--quiet", "--no-checkout", pin.url, str(destination)],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(destination), "checkout", "--quiet", "--detach", pin.revision],
        check=True,
    )
    actual = source_revision(destination)
    if actual != pin.revision:
        raise RuntimeError(f"Checked out {actual}, expected {pin.revision}")
    return destination
