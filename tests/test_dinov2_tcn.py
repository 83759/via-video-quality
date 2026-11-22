"""Verify the real timm encoder contract without downloading pretrained weights."""

import unittest
from unittest.mock import patch

import timm
import torch
from PIL import Image

from methods.dinov2_tcn.model import DINOv2Encoder


class DINOEncoderTests(unittest.TestCase):
    def test_encoder_requests_pretrained_weights_and_freezes_real_vit(self):
        torch.set_num_threads(1)
        name = "vit_small_patch14_dinov2.lvd142m"
        options = {"num_classes": 0, "img_size": 224, "dynamic_img_size": True}
        backbone = timm.create_model(name, pretrained=False, **options)
        with patch("timm.create_model", return_value=backbone) as builder:
            encoder = DINOv2Encoder()
        builder.assert_called_once_with(name, pretrained=True, **options)
        self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))
        image = Image.new("RGB", (240, 260), (80, 120, 40))
        pixels = encoder.preprocess(image).unsqueeze(0)
        self.assertEqual(tuple(pixels.shape), (1, 3, 224, 224))
        encoder.train()
        features = encoder(pixels)
        self.assertEqual(tuple(features.shape), (1, 384))
        self.assertTrue(torch.isfinite(features).all())
        self.assertFalse(features.requires_grad)
        self.assertFalse(encoder.backbone.training)


if __name__ == "__main__":
    unittest.main()
