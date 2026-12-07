import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import TrOCRConfig, ViTConfig, VisionEncoderDecoderConfig, VisionEncoderDecoderModel

from finetune_trocr import MODEL_NAME, create_model


def small_config():
    encoder = ViTConfig(
        image_size=16, patch_size=4, hidden_size=16,
        num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
    )
    decoder = TrOCRConfig(
        vocab_size=16, d_model=16, decoder_layers=1,
        decoder_attention_heads=2, decoder_ffn_dim=32, max_position_embeddings=32,
    )
    return VisionEncoderDecoderConfig.from_encoder_decoder_configs(encoder, decoder)


class TrOCRInitializationTests(unittest.TestCase):
    def setUp(self):
        self.processor = SimpleNamespace(
            tokenizer=SimpleNamespace(cls_token_id=0, pad_token_id=1, sep_token_id=2)
        )

    def test_scratch_initializes_weights_and_saves_generation_config(self):
        with patch.object(VisionEncoderDecoderConfig, "from_pretrained", side_effect=lambda _: small_config()), \
             patch.object(VisionEncoderDecoderModel, "from_pretrained", wraps=VisionEncoderDecoderModel.from_pretrained) as load:
            torch.manual_seed(1)
            first = create_model(self.processor)
            torch.manual_seed(2)
            second = create_model(self.processor)
            load.assert_not_called()

        self.assertFalse(torch.equal(
            first.encoder.embeddings.patch_embeddings.projection.weight,
            second.encoder.embeddings.patch_embeddings.projection.weight,
        ))
        self.assertEqual(first.generation_config.decoder_start_token_id, 0)
        self.assertEqual(first.generation_config.pad_token_id, 1)
        self.assertEqual(first.generation_config.eos_token_id, 2)

        first.eval()
        pixels = torch.randn(1, 3, 16, 16)
        loss = first(pixel_values=pixels, labels=torch.tensor([[3, 4, 2]])).loss
        self.assertTrue(torch.isfinite(loss))
        with tempfile.TemporaryDirectory() as output:
            first.save_pretrained(output)
            restored = VisionEncoderDecoderModel.from_pretrained(output)
            restored.eval()
            self.assertEqual(restored.generation_config.eos_token_id, 2)
            self.assertEqual(restored.generate(pixels, max_new_tokens=2).shape[0], 1)

    def test_pretrained_mode_loads_weights(self):
        model = VisionEncoderDecoderModel(config=small_config())
        with patch.object(VisionEncoderDecoderModel, "from_pretrained", return_value=model) as load:
            self.assertIs(create_model(self.processor, pretrained=True), model)
        load.assert_called_once_with(MODEL_NAME)
        self.assertEqual(model.generation_config.decoder_start_token_id, 0)


if __name__ == "__main__":
    unittest.main()
