# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
import pathlib
import unittest
from transformers import is_vision_available
from transformers.testing_utils import require_vision

if is_vision_available():
    from PIL import Image
    from tests.fixtures.coco_utils import (
        coco_image_exists,
        get_coco_fixtures_dir,
        get_coco_image_and_annotations,
        load_coco_annotations,
        load_coco_image,
        load_coco_images,
        load_coco_panoptic_masks_dir,
    )

@require_vision
class CocoFixturesTest(unittest.TestCase):
    """Test suite for COCO fixture loading utilities."""

    def test_get_coco_fixtures_dir(self):
        fixtures_dir = get_coco_fixtures_dir()
        self.assertIsInstance(fixtures_dir, pathlib.Path)
        self.assertTrue(fixtures_dir.exists())

    def test_coco_image_exists(self):
        self.assertTrue(coco_image_exists("000000039769"))
        self.assertTrue(coco_image_exists(39769))
        self.assertFalse(coco_image_exists("999999999999"))

    def test_load_coco_image_by_string_id(self):
        image = load_coco_image("000000039769")
        self.assertIsInstance(image, Image.Image)

    def test_load_coco_image_by_int_id(self):
        image = load_coco_image(39769)
        self.assertIsInstance(image, Image.Image)

    def test_load_coco_image_with_resize(self):
        resized_image = load_coco_image("000000039769", size=(800, 800))
        self.assertIsInstance(resized_image, Image.Image)
        self.assertEqual(resized_image.size, (800, 800))

    def test_load_coco_image_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_coco_image("999999999999")

    def test_load_coco_images_multiple(self):
        image_ids = ["000000039769", "000000004016"]
        images = load_coco_images(image_ids)
        self.assertEqual(len(images), 2)

    def test_load_coco_annotations_detection(self):
        annotations = load_coco_annotations(annotation_type="detection")
        self.assertIsInstance(annotations, list)

    def test_load_coco_panoptic_masks_dir(self):
        masks_dir = load_coco_panoptic_masks_dir()
        self.assertIsInstance(masks_dir, pathlib.Path)
        self.assertTrue(masks_dir.exists())

    def test_get_coco_image_and_annotations(self):
        image, annotations = get_coco_image_and_annotations("000000039769")
        self.assertIsInstance(image, Image.Image)
        self.assertIsInstance(annotations, list)
