"""Sampled text decoding options of run_adaeval_visual_search_sharded.py."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/run_adaeval_visual_search_sharded.py"
SPEC = importlib.util.spec_from_file_location("visual_search_sharded_sampling", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

BASE = ["--mode", "unified", "--tool-prompt-protocol", "four_mode_0917"]
SAMPLED = ["--do-sample", "--temperature", "1.0", "--sampling-seed", "20260925"]


def parse(directory, *extra):
    return MODULE.parse_args([*BASE, "--output-root", directory, *extra])


class SamplingOptionTests(unittest.TestCase):
    def test_greedy_is_recorded_and_passes_nothing_to_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parse(directory)
            self.assertEqual(MODULE.decoding_record(args), {"do_sample": False})
            model_args = MODULE.mode_model_args(args, Path(directory) / "shard_0")
            self.assertNotIn("text_do_sample", model_args)
            self.assertEqual(model_args["image_seed_base"], 42)

    def test_sampling_reaches_the_model_and_varies_image_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parse(directory, *SAMPLED)
            self.assertEqual(
                MODULE.decoding_record(args),
                {"do_sample": True, "temperature": 1.0, "sampling_seed": 20260925},
            )
            model_args = MODULE.mode_model_args(args, Path(directory) / "shard_0")
            self.assertEqual(model_args["text_do_sample"], True)
            self.assertEqual(model_args["text_temperature"], 1.0)
            self.assertEqual(model_args["text_sampling_seed"], 20260925)
            self.assertEqual(model_args["image_seed_base"], 20260925)
            config = MODULE.build_shard_config(args, 0, Path(directory) / "shard_0")
            json.dumps(config)

    def test_top_p_is_recorded_and_reaches_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parse(directory, *SAMPLED, "--top-p", "0.95")
            self.assertEqual(
                MODULE.decoding_record(args),
                {"do_sample": True, "temperature": 1.0, "sampling_seed": 20260925, "top_p": 0.95},
            )
            model_args = MODULE.mode_model_args(args, Path(directory) / "shard_0")
            self.assertEqual(model_args["text_top_p"], 0.95)
            self.assertNotIn("text_top_p", MODULE.mode_model_args(parse(directory, *SAMPLED), Path(directory)))

    def test_top_k_is_recorded_and_reaches_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parse(directory, *SAMPLED, "--top-p", "0.95", "--top-k", "50")
            self.assertEqual(
                MODULE.decoding_record(args),
                {"do_sample": True, "temperature": 1.0, "sampling_seed": 20260925, "top_p": 0.95, "top_k": 50},
            )
            model_args = MODULE.mode_model_args(args, Path(directory) / "shard_0")
            self.assertEqual((model_args["text_top_p"], model_args["text_top_k"]), (0.95, 50))
            self.assertNotIn("text_top_k", MODULE.mode_model_args(parse(directory, *SAMPLED), Path(directory)))

    def test_token_budget_and_restarts_are_recorded_and_reach_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parse(directory, *SAMPLED, "--max-new-tokens", "2048", "--restart-after-capped-rounds", "3")
            self.assertEqual(
                MODULE.decoding_record(args),
                {"do_sample": True, "temperature": 1.0, "sampling_seed": 20260925, "max_new_tokens": 2048,
                 "restart_after_capped_rounds": 3, "max_question_restarts": 2},
            )
            model_args = MODULE.mode_model_args(args, Path(directory) / "shard_0")
            self.assertEqual((model_args["text_max_new_tokens"], model_args["restart_after_capped_rounds"],
                              model_args["max_question_restarts"]), (2048, 3, 2))
            plain = MODULE.mode_model_args(parse(directory, *SAMPLED), Path(directory))
            self.assertNotIn("text_max_new_tokens", plain)
            self.assertNotIn("restart_after_capped_rounds", plain)

    def test_round_redraws_are_recorded_and_reach_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parse(directory, *SAMPLED, "--max-new-tokens", "2048", "--round-redraws", "3")
            self.assertEqual(
                MODULE.decoding_record(args),
                {"do_sample": True, "temperature": 1.0, "sampling_seed": 20260925, "max_new_tokens": 2048,
                 "max_round_redraws": 3},
            )
            model_args = MODULE.mode_model_args(args, Path(directory) / "shard_0")
            self.assertEqual(model_args["max_round_redraws"], 3)
            self.assertNotIn("max_round_redraws", MODULE.mode_model_args(parse(directory, *SAMPLED), Path(directory)))

    def test_runaway_policy_is_recorded_and_reaches_the_model(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parse(directory, *SAMPLED, "--round-redraws", "3", "--question-redraws", "6",
                         "--runaway-stop", "32,12,0.01", "--abandon-runaway")
            record = MODULE.decoding_record(args)
            self.assertEqual({k: record[k] for k in ("max_round_redraws", "max_question_redraws", "runaway_stop",
                                                     "abandon_runaway")},
                             {"max_round_redraws": 3, "max_question_redraws": 6, "runaway_stop": [32, 12, 0.01],
                              "abandon_runaway": True})
            model_args = MODULE.mode_model_args(args, Path(directory) / "shard_0")
            self.assertEqual((model_args["max_question_redraws"], model_args["runaway_stop"], model_args["abandon_runaway"]),
                             (6, [32, 12, 0.01], True))
            plain = MODULE.decoding_record(parse(directory, *SAMPLED))
            self.assertFalse({"max_question_redraws", "runaway_stop", "abandon_runaway"} & set(plain))

    def test_incomplete_sampling_options_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for extra in (
                ["--do-sample"],
                ["--do-sample", "--temperature", "1.0"],
                ["--do-sample", "--sampling-seed", "3"],
                ["--do-sample", "--temperature", "0", "--sampling-seed", "3"],
                ["--temperature", "1.0"],
                ["--sampling-seed", "3"],
                ["--top-p", "0.95"],
                [*SAMPLED, "--top-p", "0"],
                [*SAMPLED, "--top-p", "1.5"],
                ["--top-k", "50"],
                [*SAMPLED, "--top-k", "0"],
                [*SAMPLED, "--max-new-tokens", "0"],
                ["--restart-after-capped-rounds", "3"],
                [*SAMPLED, "--restart-after-capped-rounds", "0"],
                [*SAMPLED, "--restart-after-capped-rounds", "3", "--max-question-restarts", "-1"],
                ["--round-redraws", "3"],
                [*SAMPLED, "--round-redraws", "0"],
                [*SAMPLED, "--question-redraws", "6"],
                [*SAMPLED, "--round-redraws", "3", "--question-redraws", "0"],
                ["--runaway-stop", "32,12,0.01"],
                [*SAMPLED, "--runaway-stop", "32,40,0.01"],
                [*SAMPLED, "--runaway-stop", "32,12,1.5"],
                [*SAMPLED, "--runaway-stop", "32,12"],
            ):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    parse(directory, *extra)

    def test_resume_refuses_a_different_decoding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "shard_0").mkdir()
            (root / "shard_0/vstar.checkpoint.jsonl").write_text("{}\n")
            sampled = parse(directory, *SAMPLED)
            manifest = {
                "tool_prompt_protocol": sampled.tool_prompt_protocol,
                "crop_coordinate_mode": sampled.crop_coordinate_mode,
                "tool_parser_sha256": MODULE.tool_parser_sha256(),
                "decoding": MODULE.decoding_record(sampled),
            }
            (root / "run_manifest.json").write_text(json.dumps(manifest))
            MODULE.validate_resume_protocol(sampled)
            for other in (
                parse(directory),
                parse(directory, "--do-sample", "--temperature", "1.0", "--sampling-seed", "1"),
                parse(directory, "--do-sample", "--temperature", "0.7", "--sampling-seed", "20260925"),
                parse(directory, *SAMPLED, "--top-p", "0.95"),
                parse(directory, *SAMPLED, "--top-k", "50"),
                parse(directory, *SAMPLED, "--max-new-tokens", "2048"),
                parse(directory, *SAMPLED, "--restart-after-capped-rounds", "3"),
                parse(directory, *SAMPLED, "--round-redraws", "3"),
                parse(directory, *SAMPLED, "--runaway-stop", "32,12,0.01"),
                parse(directory, *SAMPLED, "--abandon-runaway"),
            ):
                with self.assertRaisesRegex(ValueError, "decoding"):
                    MODULE.validate_resume_protocol(other)

    def test_manifest_without_decoding_is_treated_as_greedy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "shard_0").mkdir()
            (root / "shard_0/vstar.checkpoint.jsonl").write_text("{}\n")
            greedy = parse(directory)
            (root / "run_manifest.json").write_text(json.dumps({
                "tool_prompt_protocol": greedy.tool_prompt_protocol,
                "crop_coordinate_mode": greedy.crop_coordinate_mode,
                "tool_parser_sha256": MODULE.tool_parser_sha256(),
            }))
            MODULE.validate_resume_protocol(greedy)
            with self.assertRaisesRegex(ValueError, "decoding"):
                MODULE.validate_resume_protocol(parse(directory, *SAMPLED))


if __name__ == "__main__":
    unittest.main()
