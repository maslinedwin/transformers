# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
import json
import pathlib
from typing import Dict, List, Optional, Tuple, Union
from transformers import is_vision_available

if is_vision_available():
    from PIL import Image

COCO_FIXTURES_DIR = pathlib.Path(__file__).parent / "tests_samples" / "COCO"

def get_coco_fixtures_dir() -> pathlib.Path:
    return COCO_FIXTURES_DIR

def coco_image_exists(image_id: Union[str, int]) -> bool:
    if not is_vision_available():
        return False
    image_path = _format_image_path(image_id)
    return image_path.exists()

def load_coco_image(image_id: Union[str, int], size: Optional[Tuple[int, int]] = None) -> "Image.Image":
    if not is_vision_available():
        raise ImportError("PIL/Pillow is required")
    image_path = _format_image_path(image_id)
    if not image_path.exists():
        raise FileNotFoundError(f"COCO image fixture not found: {image_path}")
    image = Image.open(image_path)
    if size is not None:
        image = image.resize(size)
    return image

def load_coco_images(image_ids: List[Union[str, int]], sizes: Optional[List[Tuple[int, int]]] = None) -> List["Image.Image"]:
    if sizes is not None and len(sizes) != len(image_ids):
        raise ValueError(f"Length mismatch")
    images = []
    for i, image_id in enumerate(image_ids):
        size = sizes[i] if sizes is not None else None
        images.append(load_coco_image(image_id, size=size))
    return images

def load_coco_annotations(annotation_type: str = "detection") -> Dict:
    if annotation_type not in ("detection", "panoptic"):
        raise ValueError(f"Invalid annotation_type")
    if annotation_type == "detection":
        annotations_path = COCO_FIXTURES_DIR / "coco_annotations.txt"
    else:
        annotations_path = COCO_FIXTURES_DIR / "coco_panoptic_annotations.txt"
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotations file not found")
    with open(annotations_path) as f:
        annotations = json.loads(f.read())
    return annotations

def load_coco_panoptic_masks_dir() -> pathlib.Path:
    masks_dir = COCO_FIXTURES_DIR / "coco_panoptic"
    if not masks_dir.exists():
        raise FileNotFoundError(f"Masks directory not found")
    return masks_dir

def get_coco_image_and_annotations(image_id: Union[str, int], annotation_type: str = "detection", image_size: Optional[Tuple[int, int]] = None) -> Tuple["Image.Image", Dict]:
    image = load_coco_image(image_id, size=image_size)
    annotations = load_coco_annotations(annotation_type=annotation_type)
    return image, annotations

def _format_image_path(image_id: Union[str, int]) -> pathlib.Path:
    if isinstance(image_id, int):
        image_id = f"{image_id:012d}"
    elif isinstance(image_id, str):
        image_id = image_id.zfill(12)
    png_path = COCO_FIXTURES_DIR / f"{image_id}.png"
    if png_path.exists():
        return png_path
    jpg_path = COCO_FIXTURES_DIR / f"{image_id}.jpg"
    if jpg_path.exists():
        return jpg_path
    return png_path
