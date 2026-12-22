# Finetune DETR

Fine-tune Facebook's [DETR](https://github.com/facebookresearch/detr) on a custom COCO dataset, either directly or through the Detectron2 wrapper.

<img alt="With pre-trained DETR" src="https://github.com/woctezuma/finetune-detr/wiki/img/pretrained_detr.jpg" width="375"> -> <img alt="With finetuned DETR" src="https://github.com/woctezuma/finetune-detr/wiki/img/finetuned_detr.jpg" width="375">

The example uses the tiny [balloon dataset](https://github.com/matterport/Mask_RCNN/tree/master/samples/balloon): 61 training images and 13 validation images.

## Reproducible inputs

Direct Python dependencies are pinned in `pyproject.toml`. External source trees are checked out at full commit hashes by the `bootstrap` command:

| Source | Revision |
| --- | --- |
| [woctezuma/detr](https://github.com/woctezuma/detr/commit/e891373a8cab93d3719afb0acff28de94c6dc6a3) | `e891373a8cab93d3719afb0acff28de94c6dc6a3` |
| [facebookresearch/detr](https://github.com/facebookresearch/detr/commit/3af9fa878e73b6894ce3596450a8d9b89d918ca9) | `3af9fa878e73b6894ce3596450a8d9b89d918ca9` |
| [facebookresearch/detectron2](https://github.com/facebookresearch/detectron2/commit/d4a5f28e01b2babbaba9f90198fb95f5c661cccd) | `d4a5f28e01b2babbaba9f90198fb95f5c661cccd` |

The pretrained DETR checkpoint URL includes its hash prefix and is downloaded with hash checking enabled. Existing source checkouts are reused only when their `HEAD` matches the required revision.

## Installation

Use Python 3.11 or 3.12 and Git. Create and activate a virtual environment, then install the packaging tools:

```bash
python -m pip install pip==24.3.1 setuptools==75.6.0 wheel==0.45.1
```

For a GPU PyTorch installation:

```bash
python -m pip install -e '.[train]'
```

For CPU-only PyTorch on Linux:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu torchvision==0.20.1+cpu
python -m pip install -e '.[train]'
```

## DETR quickstart

Run these commands from the repository root.

### 1. Check out the pinned source

```bash
python -m finetune_detr bootstrap --workspace .cache --source detr
```

### 2. Prepare and validate the dataset

The VIA input directory must have this structure:

```text
data/balloon/
├ train/
│  ├ via_region_data.json
│  └ images...
└ val/
   ├ via_region_data.json
   └ images...
```

Convert it to COCO format and validate the result:

```bash
python -m finetune_detr convert \
  --input-dir data/balloon \
  --output-dir data/custom \
  --categories balloon \
  --first-class-index 0
python -m finetune_detr validate-data --coco-path data/custom --num-classes 1
```

The converted dataset has this structure:

```text
data/custom/
├ annotations/
│  ├ custom_train.json
│  └ custom_val.json
├ train2017/
└ val2017/
```

If the dataset is already in this COCO format, skip `convert`. Validation checks images, image dimensions, category IDs, annotation references, and bounding boxes.

### 3. Prepare pretrained weights

```bash
python -m finetune_detr prepare-checkpoint \
  --output .cache/detr-r50_no-class-head.pth
```

This removes the pretrained classification head so DETR can learn the custom categories.

### 4. Fine-tune and evaluate

```bash
python -m finetune_detr train --config configs/detr_balloon.json
python -m finetune_detr evaluate \
  --config configs/detr_balloon.json \
  --checkpoint outputs/detr/checkpoint.pth
```

The example config selects `cuda`. For CPU training, append `--device cpu` to both commands. Use `--dry-run` with `train` or `evaluate` to inspect the resolved upstream arguments without running training.

The output directory contains:

- `config.json`: the fully resolved configuration used for the run;
- `checkpoint.pth`: the latest model, optimizer, scheduler, and epoch state;
- `log.txt`: training and validation metrics;
- `eval.pth` and `eval/`: COCO evaluation artifacts.

## Category indexing

Category indexing must match `num_classes`.

| Backend | Category IDs | `num_classes` |
| --- | --- | --- |
| DETR, zero-based | `0` for one class | `1` |
| DETR, one-based | `1` for one class | `2`; ID `0` is a dummy class |
| Detectron2 | Contiguous IDs starting at `1` | Number of object classes |

DETR reserves a separate `no-object` class. It is not included in the values above. Training and validation category IDs and names must match exactly.

## Configuration

JSON configs are in `configs/`. Relative paths are resolved from the config file, not from the shell's working directory. Unknown keys, invalid value types, inconsistent resize settings, and incompatible attention dimensions are rejected before training.

Common CLI overrides include:

```bash
python -m finetune_detr train \
  --config configs/detr_balloon.json \
  --coco-path /absolute/path/to/custom \
  --output-dir /absolute/path/to/output \
  --source-dir /absolute/path/to/detr \
  --device cpu \
  --epochs 10 \
  --num-classes 1
```

For multiple categories, pass a comma-separated list to `convert`, such as `--categories balloon,person`, and set `num_classes` from the highest category ID plus one for DETR.

## Detectron2 wrapper

The optional Detectron2 backend supports bounding-box detection, not segmentation. Install its pinned Python dependencies and source tree:

```bash
python -m pip install -e '.[train,detectron2]'
python -m finetune_detr bootstrap \
  --workspace .cache \
  --source detr-upstream \
  --source detectron2
python -m pip install --no-deps -e .cache/detectron2
```

The optional extra uses headless OpenCV, so no system `libGL` installation is needed. The runner also provides the legacy Pillow constant aliases required by the pinned Detectron2 source.

Convert the pretrained weights, then train and evaluate:

```bash
python -m finetune_detr prepare-detectron2-checkpoint \
  --source-dir .cache/detr-upstream \
  --output .cache/converted_model.pth
python -m finetune_detr train-detectron2 --config configs/detectron2_balloon.json
python -m finetune_detr evaluate-detectron2 \
  --config configs/detectron2_balloon.json \
  --checkpoint outputs/detectron2/model_final.pth
```

Detectron2 requires contiguous one-based category IDs. When converting a dataset for this backend, use `--first-class-index 1`; `num_classes` is the number of object classes. Its evaluation command writes `metrics.json` in the output directory. Building Detectron2 requires a compatible C++ toolchain. The CI smoke test covers the direct DETR backend, not the optional Detectron2 runtime.

## Colab notebooks

The notebooks are thin demos of the same CLI and contain no saved outputs.

- [Fine-tune DETR](https://colab.research.google.com/github/woctezuma/finetune-detr/blob/master/finetune_detr.ipynb)
- [Fine-tune DETR with Detectron2](https://colab.research.google.com/github/woctezuma/finetune-detr/blob/master/finetune_detectron2.ipynb)

Set the environment variables shown in the notebooks to override repository, dataset, source, checkpoint, output, and device paths.

## Verification

Run the lightweight tests:

```bash
python -m unittest discover -s tests -t . -v
```

After installing the training dependencies and bootstrapping DETR, run the real CPU smoke test:

```bash
DETR_RUN_TRAINING_SMOKE=1 \
DETR_TEST_SOURCE=.cache/detr \
python -m unittest tests.test_training_smoke -v
```

The smoke test generates two training images and one validation image, performs one optimizer step, saves and loads a checkpoint, and runs COCO evaluation. The [CI workflow](.github/workflows/ci.yml) runs this test on Python 3.11 with pinned CPU PyTorch wheels and pinned GitHub Actions revisions.

## Metrics

Monitor:

- bounding-box Average Precision and Recall from COCO evaluation;
- total, classification, L1 bounding-box, and GIoU losses;
- class error and cardinality error.

Compare metrics only when the dataset split, model configuration, checkpoint, and software stack are equivalent. A fixed seed improves repeatability on the same stack but does not guarantee bitwise identical results across hardware.

## Historical results

The original notebook reported acceptable balloon results after 10 epochs and also published a 300-epoch run. Those artifacts were produced with the former unpinned environment, so they are historical references rather than baselines for the pinned configuration:

- [300-epoch checkpoint](https://drive.google.com/file/d/1BCtf4FxHl7F9ZJjxJ_lXymg_DAOxsMJQ/view?usp=sharing)
- [300-epoch log](https://drive.google.com/file/d/13wkKqRikEwjrDARaLg88qt7uJsk_cZzQ/view?usp=sharing)

## References

- [DETR paper](https://arxiv.org/abs/2005.12872) and [model zoo](https://github.com/facebookresearch/detr#model-zoo)
- [DETR Detectron2 wrapper](https://github.com/facebookresearch/detr/tree/main/d2)
- [Balloon dataset](https://github.com/matterport/Mask_RCNN/tree/master/samples/balloon)
- [COCO dataset format](https://cocodataset.org/#format-data)
- [VIA2COCO](https://github.com/woctezuma/VIA2COCO), whose conversion workflow is implemented locally and deterministically in this project

## License

MIT. See [LICENSE](LICENSE).
