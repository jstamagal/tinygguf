import unittest

from tinygguf.gguf_io import Header, KV, TensorInfo, T_ARRAY, T_STRING, T_UINT32
from tinygguf.layers import slice_layers


def model(n, **fields):
    kvs = {"general.architecture": KV("general.architecture", T_STRING, "test")}
    for name, value in {"block_count": n, **fields}.items():
        key = "test." + name
        kvs[key] = KV(key, T_UINT32, value)
    tensors = [TensorInfo(f"blk.{i}.attn.weight", [256, 4], 12) for i in range(n)]
    return Header(3, kvs, tensors)


class TestSpeedLayers(unittest.TestCase):
    def test_late_quant_variant_is_reported_without_forcing_more_layers(self):
        h = model(8)
        h.tensors[3].name = "blk.3.other.weight"
        h.tensors[7].ggml_type = 17
        messages = []
        self.assertEqual(slice_layers(h, log=messages.append), 4)
        self.assertIn("kept 2/3 distinct layer layouts", "\n".join(messages))
        self.assertEqual([t.ggml_type for t in h.tensors], [12] * 4)

    def test_loop_and_explicit_minimum_survive_mtp_removal(self):
        for minimum, expected in [(6, 18), (20, 20)]:
            with self.subTest(minimum=minimum):
                h = model(25, nextn_predict_layers=1, **{"loop.start": 6, "loop.end": 18})
                key = "test.attention.head_count"
                h.kvs[key] = KV(key, T_ARRAY, list(range(25)), T_UINT32)
                self.assertEqual(slice_layers(h, minimum, log=lambda _: None), expected)
                self.assertEqual(h.get("test.block_count"), expected)
                self.assertEqual(h.get("test.nextn_predict_layers"), 0)
                self.assertEqual(h.get("test.loop.end"), 18)
                self.assertEqual(h.get(key), list(range(expected)))
                self.assertEqual(len(h.tensors), expected)

    def test_loop_must_fit_before_mtp(self):
        h = model(8, nextn_predict_layers=1, **{"loop.end": 8})
        with self.assertRaisesRegex(ValueError, "loop.end"):
            slice_layers(h)
