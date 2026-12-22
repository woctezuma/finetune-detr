import json
import struct
import zlib
from pathlib import Path


def _chunk(kind, data):
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def write_png(path, color=(80, 120, 160), size=(32, 32)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(color) * width
    payload = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
    payload += _chunk(b"IDAT", zlib.compress(row * height)) + _chunk(b"IEND", b"")
    path.write_bytes(payload)


def _image_record(image_id, file_name):
    return {"id": image_id, "file_name": file_name, "width": 32, "height": 32}


def _annotation(annotation_id, image_id, category_id):
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "iscrowd": 0,
        "area": 256,
        "bbox": [8, 8, 16, 16],
        "segmentation": [[8, 8, 24, 8, 24, 24, 8, 24]],
    }


def write_coco_dataset(root, first_class_index=0):
    root = Path(root)
    for split, image_dir_name, annotation_name, count in [
        ("train", "train2017", "custom_train.json", 2),
        ("val", "val2017", "custom_val.json", 1),
    ]:
        images = []
        annotations = []
        for index in range(count):
            image_id = index if split == "train" else 2
            file_name = f"{split}_{index}.png"
            write_png(root / image_dir_name / file_name, color=(80 + index * 20, 120, 160))
            images.append(_image_record(image_id, file_name))
            annotations.append(_annotation(index, image_id, first_class_index))
        annotation_dir = root / "annotations"
        annotation_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "info": {"description": "Synthetic smoke dataset"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [
                {"id": first_class_index, "name": "balloon", "supercategory": "N/A"}
            ],
        }
        with (annotation_dir / annotation_name).open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return root


def write_via_dataset(root):
    root = Path(root)
    for split, count in [("train", 2), ("val", 1)]:
        records = {}
        for index in range(count):
            file_name = f"{split}_{index}.png"
            write_png(root / split / file_name, color=(90, 110 + index * 20, 150))
            records[f"{split}_{index}"] = {
                "filename": file_name,
                "regions": {
                    "region_0": {
                        "shape_attributes": {
                            "name": "polygon",
                            "all_points_x": [8, 24, 24, 8],
                            "all_points_y": [8, 8, 24, 24],
                        },
                        "region_attributes": {"label": "balloon"},
                    }
                },
            }
        with (root / split / "via_region_data.json").open("w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return root


def smoke_config(dataset, source, output):
    return {
        "coco_path": str(Path(dataset).resolve()),
        "output_dir": str(Path(output).resolve()),
        "detr_source": str(Path(source).resolve()),
        "num_classes": 1,
        "epochs": 1,
        "batch_size": 2,
        "num_workers": 0,
        "device": "cpu",
        "seed": 42,
        "lr": 0.0001,
        "lr_backbone": 0.0,
        "backbone": "resnet18",
        "enc_layers": 1,
        "dec_layers": 1,
        "dim_feedforward": 64,
        "hidden_dim": 32,
        "dropout": 0.0,
        "nheads": 4,
        "num_queries": 10,
        "aux_loss": False,
        "pretrained_backbone": False,
        "resize_min": 32,
        "resize_max": 64,
    }


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path
