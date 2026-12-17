"""CPU checks of packed trajectory training (ThinkMorph/train/trajectory_packing.py); no model is loaded.

MergeTest packs synthetic trajectories one by one with PackedDataset.pack_sequence and merges them, and requires the
result to equal PackedDataset's own multi-sample pack of the same samples. ObjectiveTest requires the per-token
weights to reproduce the independent-slot objective of pretrain_unified_navit.py. The GPU side (gradients, speed,
memory) is --pack_check of the trainer.
"""
import copy
import random
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

THINKMORPH = Path(__file__).resolve().parents[2] / "ThinkMorph"
if str(THINKMORPH) not in sys.path:
    sys.path.insert(0, str(THINKMORPH))

from data.data_utils import get_flattened_position_ids_extrapolate  # noqa: E402
from data.dataset_base import DataConfig, PackedDataset  # noqa: E402
from train.trajectory_packing import (  # noqa: E402
    merge_trajectory_batches, needed_groups, round_scales, split_into_groups, token_weights,
)


def packer():
    dataset = PackedDataset.__new__(PackedDataset)
    dataset.data_config = DataConfig({}, text_cond_dropout_prob=0.0, vit_cond_dropout_prob=0.0,
                                     vae_cond_dropout_prob=0.0, vae_image_downsample=16, max_latent_size=64,
                                     vit_patch_size=14, max_num_patch_per_side=70)
    dataset.use_flex = False
    dataset.max_num_tokens = 16384
    dataset.bos_token_id, dataset.eos_token_id, dataset.start_of_image, dataset.end_of_image = 1, 2, 3, 4
    dataset.get_flattened_position_ids = get_flattened_position_ids_extrapolate
    return dataset


def text(loss):
    return dict(type="text", enable_cfg=0, loss=loss, special_token_loss=0, special_token_label=None)


def image(kind, loss=0):
    return dict(type=kind, enable_cfg=0, loss=loss, special_token_loss=0, special_token_label=None)


def trajectory(seed, edit):
    """System text, the input image to ViT and VAE, the question, then either an answer or think + edited image +
    answer (image editing); image sizes differ per trajectory so latents need padding."""
    g = torch.Generator().manual_seed(seed)
    h, w = 14 * 16 * (1 + seed % 2), 14 * 16 * (2 - seed % 2)
    rand_ids = lambda n: torch.randint(10, 1000, (n,), generator=g).tolist()
    images = [torch.rand(3, h, w, generator=g), torch.rand(3, 32 * (1 + seed % 3), 48, generator=g)]
    plan = [text(0), image("vit_image"), image("vae_image"), text(0), text(1)]
    texts = [rand_ids(7 + seed), rand_ids(5), rand_ids(4 + seed)]
    if edit:
        images.append(torch.rand(3, 64, 32 * (1 + seed % 2), generator=g))
        plan += [image("vae_image", loss=1), text(1)]
        texts.append(rand_ids(3))
    # vae images are fed after the vit copy of the input image
    return dict(sequence_plan=plan, text_ids_list=texts,
                image_tensor_list=[images[0], images[0][:, :images[1].shape[1], :images[1].shape[2]]] + images[2:])


def single(dataset, sample):
    status = dataset.set_sequence_status()
    status = dataset.pack_sequence(copy.deepcopy(sample), status)
    data = dataset.to_tensor(status)
    return data


class MergeTest(unittest.TestCase):
    def test_merge_equals_native_multi_sample_pack(self):
        dataset = packer()
        samples = [trajectory(seed, edit=seed % 2 == 0) for seed in range(4)]
        np.random.seed(7)
        random.seed(7)
        parts = [single(dataset, sample) for sample in samples]
        np.random.seed(7)
        random.seed(7)
        status = dataset.set_sequence_status()
        for sample in samples:
            status = dataset.pack_sequence(copy.deepcopy(sample), status)
        native = dataset.to_tensor(status)

        for part in parts:   # the trainer encodes each trajectory's own padded images
            part["padded_latent"] = part.pop("padded_images")
            part.pop("ce_loss_weights")
        merged = merge_trajectory_batches(parts)
        native.pop("ce_loss_weights")
        native_images = native.pop("padded_images")
        merged_latent = merged.pop("padded_latent")
        self.assertEqual(set(merged), set(native))
        for key, value in native.items():
            with self.subTest(key):
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(merged[key], value))
                elif key == "nested_attention_masks":
                    self.assertEqual(len(merged[key]), len(value))
                    for a, b in zip(merged[key], value):
                        self.assertTrue(torch.equal(a, b))
                else:
                    self.assertEqual(merged[key], value)
        # Each image, cropped to its own size, is the same in the merged and the native padding.
        self.assertEqual(merged_latent.shape[0], native_images.shape[0])
        sizes = [img.shape for sample in samples for img, item in
                 zip(sample["image_tensor_list"], [i for i in sample["sequence_plan"] if i["type"] != "text"])
                 if item["type"] == "vae_image"]
        for index, (_, h, w) in enumerate(sizes):
            self.assertTrue(torch.equal(merged_latent[index, :, :h, :w], native_images[index, :, :h, :w]))
        self.assertEqual(merged["sample_lens"], [part["sample_lens"][0] for part in parts])

    def test_flex_batches_are_refused(self):
        with self.assertRaises(ValueError):
            merge_trajectory_batches([{"sequence_length": 1, "split_lens": [1]}])


class GroupingTest(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(needed_groups([3900, 3800, 3700, 3600], 32768), 1)
        self.assertEqual(needed_groups([12000, 12000, 12000, 1000], 32768), 2)
        self.assertEqual(needed_groups([16000, 16000, 16000, 16000], 32768), 2)
        self.assertEqual(needed_groups([40000, 10, 10, 10], 32768), 2)
        self.assertEqual(split_into_groups([1, 1, 1, 1], 1), [[0, 1, 2, 3]])
        self.assertEqual(split_into_groups([12000, 12000, 12000, 1000], 2), [[0, 1], [2, 3]])
        # A rank that needs one forward splits as the slowest rank needs, keeping the order.
        self.assertEqual(split_into_groups([10, 20, 30, 40], 4), [[0], [1], [2], [3]])
        self.assertEqual(split_into_groups([10, 20, 30, 40], 2), [[0, 1, 2], [3]])
        with self.assertRaises(ValueError):
            split_into_groups([1, 2], 3)


class ObjectiveTest(unittest.TestCase):
    def test_token_weights_reproduce_the_independent_objective(self):
        g = torch.Generator().manual_seed(0)
        world, accumulation, slots = 4, 2, 2
        # ce/mse token counts of every trajectory: [round][rank][slot]; round 1 has no MSE target at all.
        ce_counts = torch.randint(1, 60, (accumulation, world, slots), generator=g)
        mse_counts = torch.randint(1, 40, (accumulation, world, slots), generator=g)
        mse_counts[1] = 0
        ce = {(r, k, s): torch.rand(int(ce_counts[r, k, s]), generator=g, dtype=torch.float64)
              for r in range(accumulation) for k in range(world) for s in range(slots)}
        mse = {(r, k, s): torch.rand(int(mse_counts[r, k, s]), 16, generator=g, dtype=torch.float64)
               for r in range(accumulation) for k in range(world) for s in range(slots)}
        N = [ce_counts[r].sum() for r in range(accumulation)]
        M = [mse_counts[r].sum() for r in range(accumulation)]
        mse_weight = 0.7
        # Independent loop: each rank's slot loss ce.sum()*W/N_r (+ mse), backward of /A; FSDP averages over ranks.
        independent = 0.0
        for (r, k, s), values in ce.items():
            slot = values.sum() * world / N[r]
            if M[r] > 0:
                slot = slot + mse_weight * mse[(r, k, s)].mean(dim=-1).sum() * world / M[r]
            independent += slot / accumulation / world
        # Packed: one forward per rank over its rounds x slots, every token weighted by its round.
        ce_scales = round_scales([n.clone() for n in N], world, accumulation)
        mse_scales = round_scales([m.clone() for m in M], world, accumulation)
        packed = 0.0
        for k in range(world):
            spans = [dict(round=r, ce=int(ce_counts[r, k, s]), mse=int(mse_counts[r, k, s]))
                     for r in range(accumulation) for s in range(slots)]
            ce_w, mse_w = token_weights(spans, ce_scales, mse_scales, "cpu")
            ce_all = torch.cat([ce[(r, k, s)] for r in range(accumulation) for s in range(slots)])
            mse_all = torch.cat([mse[(r, k, s)] for r in range(accumulation) for s in range(slots)])
            rank = (ce_all * ce_w.double()).sum() + mse_weight * (mse_all.mean(dim=-1) * mse_w.double()).sum()
            packed += rank / world
        self.assertAlmostEqual(float(packed), float(independent), places=5)
        self.assertEqual(float(mse_scales[1]), 0.0)


if __name__ == "__main__":
    unittest.main()
