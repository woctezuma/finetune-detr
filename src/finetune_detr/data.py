import json
import math
import shutil
import warnings
from pathlib import Path

SPLITS = {
    "train": ("train2017", "custom_train.json"),
    "val": ("val2017", "custom_val.json"),
}


def _load_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_split(root, split, num_classes):
    image_dir_name, annotation_name = SPLITS[split]
    image_dir = root / image_dir_name
    annotation_path = root / "annotations" / annotation_name
    if not image_dir.is_dir():
        raise ValueError(f"Missing image directory: {image_dir}")
    if not annotation_path.is_file():
        raise ValueError(f"Missing annotation file: {annotation_path}")
    data = _load_json(annotation_path)
    if not isinstance(data, dict):
        raise ValueError(f"{annotation_path} must contain a JSON object")
    for key in ("images", "annotations", "categories"):
        if not isinstance(data.get(key), list) or not data[key]:
            raise ValueError(f"{annotation_path}: {key} must be a non-empty list")

    categories = {}
    for category in data["categories"]:
        category_id = category.get("id")
        name = category.get("name")
        if type(category_id) is not int or category_id < 0:
            raise ValueError(f"{annotation_path}: category IDs must be non-negative integers")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{annotation_path}: category names must be non-empty strings")
        if category_id in categories:
            raise ValueError(f"{annotation_path}: duplicate category ID {category_id}")
        if num_classes is not None and category_id >= num_classes:
            raise ValueError(
                f"{annotation_path}: category ID {category_id} requires num_classes > {category_id}"
            )
        categories[category_id] = name

    images = {}
    from PIL import Image

    for image in data["images"]:
        image_id = image.get("id")
        file_name = image.get("file_name")
        if type(image_id) is not int:
            raise ValueError(f"{annotation_path}: image IDs must be integers")
        if image_id in images:
            raise ValueError(f"{annotation_path}: duplicate image ID {image_id}")
        if not isinstance(file_name, str) or not file_name or Path(file_name).name != file_name:
            raise ValueError(f"{annotation_path}: image file_name must be a plain file name")
        image_path = image_dir / file_name
        if not image_path.is_file():
            raise ValueError(f"Missing image: {image_path}")
        with Image.open(image_path) as handle:
            size = handle.size
            handle.verify()
        if "width" in image and image["width"] != size[0]:
            raise ValueError(f"{image_path}: width does not match its COCO record")
        if "height" in image and image["height"] != size[1]:
            raise ValueError(f"{image_path}: height does not match its COCO record")
        images[image_id] = file_name

    annotation_ids = set()
    for annotation in data["annotations"]:
        annotation_id = annotation.get("id")
        if type(annotation_id) is not int:
            raise ValueError(f"{annotation_path}: annotation IDs must be integers")
        if annotation_id in annotation_ids:
            raise ValueError(f"{annotation_path}: duplicate annotation ID {annotation_id}")
        annotation_ids.add(annotation_id)
        if annotation.get("image_id") not in images:
            raise ValueError(f"{annotation_path}: annotation {annotation_id} references an unknown image")
        if annotation.get("category_id") not in categories:
            raise ValueError(f"{annotation_path}: annotation {annotation_id} references an unknown category")
        bbox = annotation.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"{annotation_path}: annotation {annotation_id} has an invalid bbox")
        if not all(_is_number(value) for value in bbox):
            raise ValueError(f"{annotation_path}: annotation {annotation_id} has a non-numeric bbox")
        if bbox[2] < 0 or bbox[3] < 0:
            raise ValueError(f"{annotation_path}: annotation {annotation_id} has a negative bbox size")

    category_records = [
        {"id": category_id, "name": categories[category_id]}
        for category_id in sorted(categories)
    ]
    report = {
        "images": len(images),
        "annotations": len(annotation_ids),
        "categories": category_records,
    }
    return report


def validate_coco_dataset(root, num_classes=None):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    if num_classes is not None and (type(num_classes) is not int or num_classes <= 0):
        raise ValueError("num_classes must be a positive integer")
    reports = {split: _validate_split(root, split, num_classes) for split in SPLITS}
    categories = reports["train"]["categories"]
    if categories != reports["val"]["categories"]:
        raise ValueError("Training and validation categories must have identical IDs and names")
    for report in reports.values():
        report.pop("categories")
    max_category_id = max(category["id"] for category in categories)
    return {
        **reports,
        "categories": categories,
        "max_category_id": max_category_id,
    }


def _polygon_area(points_x, points_y):
    area = 0.0
    for index, x_value in enumerate(points_x):
        next_index = (index + 1) % len(points_x)
        area += x_value * points_y[next_index] - points_x[next_index] * points_y[index]
    return abs(area) / 2


def _via_regions(record):
    regions = record.get("regions", {})
    if isinstance(regions, dict):
        return list(regions.values())
    if isinstance(regions, list):
        return regions
    raise ValueError("VIA regions must be an object or a list")


def _convert_via_split(source_dir, image_output_dir, annotation_output_path, categories, super_categories, first_class_index):
    from PIL import Image

    source_dir = Path(source_dir)
    annotation_path = source_dir / "via_region_data.json"
    raw = _load_json(annotation_path)
    records = raw.get("_via_img_metadata", raw) if isinstance(raw, dict) else None
    if not isinstance(records, dict) or not records:
        raise ValueError(f"{annotation_path} does not contain VIA image records")
    category_ids = {
        name: category_id
        for category_id, name in enumerate(categories, start=first_class_index)
    }
    coco = {
        "info": {"description": "Converted from VIA", "version": "1.0"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": category_ids[name], "name": name, "supercategory": super_category}
            for name, super_category in zip(categories, super_categories)
        ],
    }
    image_sources = []
    annotation_id = 0
    for image_id, record in enumerate(records.values()):
        file_name = record.get("filename")
        if not isinstance(file_name, str) or not file_name or Path(file_name).name != file_name:
            raise ValueError(f"{annotation_path}: invalid VIA filename {file_name!r}")
        image_path = source_dir / file_name
        if not image_path.is_file():
            raise ValueError(f"Missing image: {image_path}")
        with Image.open(image_path) as handle:
            width, height = handle.size
            handle.verify()
        coco["images"].append(
            {"id": image_id, "file_name": file_name, "width": width, "height": height}
        )
        image_sources.append((image_path, Path(image_output_dir) / file_name))
        for region in _via_regions(record):
            attributes = region.get("region_attributes", {})
            label = attributes.get("label", categories[0])
            if label not in category_ids:
                warnings.warn(f"Skipping unknown category {label!r} in {file_name}", stacklevel=2)
                continue
            shape = region.get("shape_attributes", {})
            points_x = shape.get("all_points_x")
            points_y = shape.get("all_points_y")
            if (
                not isinstance(points_x, list)
                or not isinstance(points_y, list)
                or len(points_x) != len(points_y)
                or len(points_x) < 3
                or not all(_is_number(value) for value in points_x + points_y)
            ):
                raise ValueError(f"{annotation_path}: {file_name} has an invalid polygon")
            min_x, max_x = min(points_x), max(points_x)
            min_y, max_y = min(points_y), max(points_y)
            segmentation = [[coordinate for pair in zip(points_x, points_y) for coordinate in pair]]
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_ids[label],
                    "iscrowd": 0,
                    "area": _polygon_area(points_x, points_y),
                    "bbox": [min_x, min_y, max_x - min_x, max_y - min_y],
                    "segmentation": segmentation,
                }
            )
            annotation_id += 1
    image_output_dir = Path(image_output_dir)
    annotation_output_path = Path(annotation_output_path)
    image_output_dir.mkdir(parents=True, exist_ok=True)
    annotation_output_path.parent.mkdir(parents=True, exist_ok=True)
    for source, destination in image_sources:
        shutil.copyfile(source, destination)
    with annotation_output_path.open("w", encoding="utf-8") as handle:
        json.dump(coco, handle, indent=2, sort_keys=True)
        handle.write("\n")


def convert_via_dataset(input_dir, output_dir, categories, super_categories=None, first_class_index=0):
    categories = list(categories)
    if not categories or any(not isinstance(name, str) or not name for name in categories):
        raise ValueError("categories must contain non-empty names")
    if len(set(categories)) != len(categories):
        raise ValueError("categories must be unique")
    if super_categories is None:
        super_categories = ["N/A"] * len(categories)
    super_categories = list(super_categories)
    if len(super_categories) != len(categories):
        raise ValueError("super_categories must have the same length as categories")
    if type(first_class_index) is not int or first_class_index < 0:
        raise ValueError("first_class_index must be a non-negative integer")
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    for split, (image_dir_name, annotation_name) in SPLITS.items():
        _convert_via_split(
            input_dir / split,
            output_dir / image_dir_name,
            output_dir / "annotations" / annotation_name,
            categories,
            super_categories,
            first_class_index,
        )
    return validate_coco_dataset(output_dir)
