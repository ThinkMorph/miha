"""Scheduling of run_adaeval_vstar_pool.py with fake worker processes.

The fake worker speaks the real protocol and writes checkpoint rows, so the
supervisor's dispatch, checkpoint switching, crash recovery, resume and merge
run for real; the merge scores with the real V* (or VSP) evaluate_function on
fake data.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("vstar_pool_under_test", REPO_ROOT / "scripts/run_adaeval_vstar_pool.py")
POOL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = POOL  # dataclasses resolve annotations through sys.modules
SPEC.loader.exec_module(POOL)

import tool_server.tf_eval.evaluator as evaluator_module  # noqa: E402
import tool_server.tf_eval.tasks as tasks_module  # noqa: E402
import tool_server.tf_eval.tasks.vsp.task as vsp_task  # noqa: E402
import tool_server.tf_eval.tasks.vstar.task as vstar_task  # noqa: E402
from prompt_protocol import FROZEN_LAKE_1001_PROMPT_SHA256  # noqa: E402
from PIL import Image  # noqa: E402

QUESTIONS = 12
IDS = [f"vstar_{index}" for index in range(QUESTIONS)]

FAKE_WORKER = textwrap.dedent(
    """
    import argparse, json, os, sys, time
    from pathlib import Path
    sys.path.insert(0, os.environ["POOL_SCRIPTS"])
    from adaeval_pool_worker import model_identity

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--reply-fd", type=int)
    args = parser.parse_args()
    reply = os.fdopen(args.reply_fd, "w", buffering=1)
    first = json.loads(args.config.read_text())
    identity = model_identity(first)
    checkpoint = first["model_args"]["model_args"]["checkpoint"]
    slow = "long" in checkpoint
    ids = os.environ["FAKE_IDS"].split(",")
    log = open(os.environ["FAKE_LOG"], "a")
    time.sleep(0.3)
    reply.write(json.dumps({"event": "ready"}) + "\\n")
    for line in sys.stdin:
        message = json.loads(line)
        if message.get("exit"):
            break
        config = json.loads(Path(message["unit"]).read_text())
        assert model_identity(config) == identity, "unit for another checkpoint"
        task = config["task_args"]
        task_name = task["task_name"]
        path = Path(task["save_to_ckpt"][task_name])
        done = set()
        if path.exists():
            done = {json.loads(l)["results"]["idx"] for l in path.read_text().splitlines() if l.strip()}
        seed = config["model_args"]["model_args"]["text_sampling_seed"]
        crash = os.environ.get("FAKE_CRASH_ONCE")
        questions = config.get("pool_sample_ids") or ids[task["shard_index"]::task["num_shards"]]
        for position, idx in enumerate(questions):
            if idx in done:
                continue
            if crash and slow and position == 1 and not os.path.exists(crash):
                open(crash, "w").close()
                os._exit(3)
            number = int(idx.split("_")[-1])
            if os.environ.get("FAKE_RULE") == "mod5":  # right iff (seed + question) % 5 == 4; uneven times
                time.sleep(0.05 + 0.15 * (number % 3))
                letter = "ABCD"[number % 4] if (seed + number) % 5 == 4 else "ABCD"[(number + 1) % 4]
            else:
                time.sleep(0.15 if slow else 0.02)
                letter = "ABCD"[(seed + number) % 4]
            if task_name == "vsp":  # every route right on navigation, "Yes" to every verify question
                answer = "R,D" if "nav" in idx else "Yes"  # final_answer is the extracted <answer> body
                payload = {"final_answer": answer, "model_response": [f"<answer>{answer}</answer>"],
                           "event_trace": []}
            else:
                payload = {"final_answer": f"<answer>{letter}</answer>", "model_response": [letter], "event_trace": []}
            error = os.environ.get("FAKE_ERROR")  # "<idx>:once:<marker>" or "<idx>:always"
            if error and slow and seed == 100 and idx == error.split(":")[0]:
                marker = error.split(":")[2] if error.split(":")[1] == "once" else None
                if marker is None or not os.path.exists(marker):
                    if marker:
                        open(marker, "w").close()
                    print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)
                    payload = {"final_answer": "GENERATION_ERROR",
                               "model_response": ["<response>GENERATION_ERROR</response>"], "event_trace": []}
            with path.open("a") as handle:
                handle.write(json.dumps({"task_name": task_name, "model_name": "thinkmorph_bagel",
                                         "results": {"idx": idx, "results": payload}}) + "\\n")
        log.write(json.dumps({"pid": os.getpid(), "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                              "checkpoint": checkpoint, "unit": message["unit"]}) + "\\n")
        log.flush()
        reply.write(json.dumps({"event": "done", "unit": message["unit"], "seconds": 0.1}) + "\\n")
    """
)


def _fake_data():
    return [
        {
            "idx": idx,
            "image": Image.new("RGB", (8, 8)),
            "text": "Q?\n(A) a\n(B) b\n(C) c\n(D) d",
            "answer": "ABCD"[index % 4],
            "category": ("direct_attributes", "relative_position")[index % 2],
            "question_id": index,
        }
        for index, idx in enumerate(IDS)
    ]


def _row(idx: str) -> str:
    """One checkpoint row with a fake answer."""
    payload = {"final_answer": "<answer>A</answer>", "model_response": ["A"], "event_trace": []}
    row = {"task_name": "vstar", "model_name": "thinkmorph_bagel", "results": {"idx": idx, "results": payload}}
    return json.dumps(row) + "\n"


# Questions decoded together, without and with the context cache (a run resumes only with the setting it started with).
BATCHED = ["--mode", "unified", "--tool-prompt-protocol", "four_mode_0917", "--base-model-path", "/fake/base",
           "--batched-generation", "--batch-size", "2", "--do-sample", "--temperature", "1.0"]
CACHED = BATCHED + ["--context-cache-gib", "8"]


class PoolFixture(unittest.TestCase):
    """Fake V* data, a fake worker and a pool run on two fake GPUs."""

    def setUp(self):
        self.patches = [
            mock.patch.object(vstar_task, "load_data_function", _fake_data),
            mock.patch.object(tasks_module, "get_task_functions", tasks_module.get_task_functions),
            mock.patch.object(evaluator_module, "get_task_functions", evaluator_module.get_task_functions),
        ]
        for patch in self.patches:
            patch.start()
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        worker = self.root / "fake_worker.py"
        worker.write_text(FAKE_WORKER)
        self.env = mock.patch.dict(
            "os.environ",
            {"POOL_SCRIPTS": str(REPO_ROOT / "scripts"), "FAKE_IDS": ",".join(IDS),
             "FAKE_LOG": str(self.root / "units.jsonl")},
        )
        self.env.start()
        self.worker = worker

    def tearDown(self):
        self.env.stop()
        for patch in reversed(self.patches):
            patch.stop()
        self.directory.cleanup()

    def plan(self):
        runs = []
        for name, seconds in (("short", 1), ("long", 10)):
            runs.append({
                "name": name,
                "checkpoint": f"/fake/{name}/model.safetensors",
                "seconds_per_question": seconds,
                "samples": [
                    {"output_root": str(self.root / name / f"sample_{k}"), "sampling_seed": 100 + k}
                    for k in range(3)
                ],
            })
        path = self.root / "plan.json"
        path.write_text(json.dumps({"unit_seconds": 20, "runs": runs}))
        return path

    def run_pool(self, plan):
        options = POOL.parse_args([
            "--plan", str(plan), "--gpus", "0,1", "--workers-per-gpu", "2",
            "--log-dir", str(self.root / "logs"), "--job-tag", "test",
            "--python-bin", sys.executable, "--worker-script", str(self.worker),
            "--load-seconds", "0.5", "--progress-interval", "1",
            "--",
            "--mode", "unified", "--tool-prompt-protocol", "four_mode_0917",
            "--base-model-path", "/fake/base", "--batch-size", "2",
            "--do-sample", "--temperature", "1.0",
        ])
        from scripts.adaeval_pool_worker import cache_task_data

        cache_task_data()
        runs = POOL.prepare(json.loads(plan.read_text()), options.runner_options, {"job_tag": "test"})
        return runs, POOL.Pool(runs, options).run()

    def units_log(self):
        return [json.loads(line) for line in (self.root / "units.jsonl").read_text().splitlines()]

    def pool_events(self):
        return [json.loads(l) for l in (self.root / "logs/test-pool-events.jsonl").read_text().splitlines()]


class PoolSchedulingTests(PoolFixture):
    def test_every_sample_is_evaluated_merged_and_resumable(self):
        plan = self.plan()
        runs, code = self.run_pool(plan)
        self.assertEqual(code, 0)
        self.assertEqual([len(s.units) for s in runs[0].samples], [1, 1, 1])
        self.assertEqual([len(s.units) for s in runs[1].samples], [6, 6, 6])
        for name in ("short", "long"):
            for k in range(3):
                root = self.root / name / f"sample_{k}"
                summary = json.loads((root / "summary.json").read_text())
                self.assertEqual(summary["parallelism"], "resident_worker_pool")
                self.assertEqual(summary["decoding"]["sampling_seed"], 100 + k)
                self.assertEqual(summary["metrics"][0]["total"], QUESTIONS)
                merged = (root / "vstar.checkpoint.jsonl").read_text().splitlines()
                self.assertEqual([json.loads(l)["results"]["idx"] for l in merged], IDS)
        # A worker process only ever serves the checkpoint it loaded.
        by_pid = {}
        for row in self.units_log():
            by_pid.setdefault(row["pid"], set()).add(row["checkpoint"])
        self.assertTrue(all(len(checkpoints) == 1 for checkpoints in by_pid.values()))
        self.assertLessEqual(len(by_pid), 4 + 2)  # four slots, at most a few switches
        # The long run gets most of the slots from the start.
        events = [json.loads(l) for l in (self.root / "logs/test-pool-events.jsonl").read_text().splitlines()]
        first_spawns = [e["run"] for e in events if e["event"] == "spawn"][:4]
        self.assertEqual(first_spawns.count("long"), 3)

        # Summaries feed the pass@k aggregator unchanged.
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/summarize_vstar_passk.py"), "--allow-partial",
             str(self.root / "long")],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("k=3 questions=12", result.stdout)

        # A second run finds nothing to do.
        units_before = len(self.units_log())
        runs, code = self.run_pool(plan)
        self.assertEqual(code, 0)
        self.assertEqual(sum(len(s.units) for r in runs for s in r.samples), 0)
        self.assertEqual(len(self.units_log()), units_before)

    def test_a_crashed_worker_loses_no_questions(self):
        crash_marker = self.root / "crashed"
        with mock.patch.dict("os.environ", {"FAKE_CRASH_ONCE": str(crash_marker)}):
            runs, code = self.run_pool(self.plan())
        self.assertTrue(crash_marker.exists())
        self.assertEqual(code, 0)
        events = [json.loads(l) for l in (self.root / "logs/test-pool-events.jsonl").read_text().splitlines()]
        self.assertTrue(any(e["event"] == "exit" and e["code"] == 3 for e in events))
        self.assertTrue(any(e["event"] == "unit_requeued" for e in events))
        for k in range(3):
            merged = (self.root / "long" / f"sample_{k}" / "vstar.checkpoint.jsonl").read_text().splitlines()
            self.assertEqual(sorted(json.loads(l)["results"]["idx"] for l in merged), sorted(IDS))

    def merged_answers(self, sample):
        rows = (self.root / "long" / sample / "vstar.checkpoint.jsonl").read_text().splitlines()
        return {json.loads(l)["results"]["idx"]: json.loads(l)["results"]["results"]["final_answer"] for l in rows}

    def test_generation_error_is_retried_alone_on_a_gpu(self):
        marker = self.root / "errored"
        with mock.patch.dict("os.environ", {"FAKE_ERROR": f"vstar_3:once:{marker}"}):
            runs, code = self.run_pool(self.plan())
        self.assertEqual(code, 0)
        self.assertTrue(marker.exists())
        answers = self.merged_answers("sample_0")
        self.assertEqual(len(answers), QUESTIONS)
        self.assertNotIn("GENERATION_ERROR", answers.values())
        aside = (self.root / "long/sample_0/shard_3/generation_errors.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(l)["results"]["idx"] for l in aside], ["vstar_3"])
        self.assertTrue(json.loads(aside[0])["pool_retry"]["out_of_memory_logged"])
        events = self.pool_events()
        names = [e["event"] for e in events]
        self.assertIn("out_of_memory", names)
        self.assertIn("generation_errors", names)
        phase = names.index("retry_phase")
        self.assertTrue(all(e["slot"].endswith("s0") for e in events[phase:] if e["event"] == "spawn"))
        # The GPU that ran out of memory kept one worker.
        oom_gpu = next(e["slot"] for e in events if e["event"] == "out_of_memory")[:4]
        retired = [e for e in events if e["event"] == "retire" and e["slot"].startswith(oom_gpu)]
        self.assertTrue(retired)

    def test_a_persistent_generation_error_is_kept(self):
        with mock.patch.dict("os.environ", {"FAKE_ERROR": "vstar_3:always"}):
            runs, code = self.run_pool(self.plan())
        self.assertEqual(code, 0)
        self.assertEqual(self.merged_answers("sample_0")["vstar_3"], "GENERATION_ERROR")
        self.assertIn("generation_errors_kept", [e["event"] for e in self.pool_events()])

    def test_resume_keeps_the_shard_count_and_refuses_another_checkpoint(self):
        plan = self.plan()
        spec = json.loads(plan.read_text())
        root = Path(spec["runs"][1]["samples"][0]["output_root"])
        from scripts.adaeval_pool_worker import cache_task_data

        cache_task_data()
        options = ["--mode", "unified", "--tool-prompt-protocol", "four_mode_0917",
                   "--base-model-path", "/fake/base", "--do-sample", "--temperature", "1.0"]
        POOL.prepare(spec, options, {})
        spec["unit_seconds"] = 1000
        runs = POOL.prepare(spec, options, {})
        self.assertEqual(len(runs[1].samples[0].units), 6)
        self.assertEqual(json.loads((root / "run_manifest.json").read_text())["num_shards"], 6)
        spec["runs"][1]["checkpoint"] = "/fake/other/model.safetensors"
        with self.assertRaisesRegex(ValueError, "was started with"):
            POOL.prepare(spec, options, {})

    def test_a_start_without_rows_leaves_the_settings_to_the_next_one(self):
        # 11-09: the manifest of a start stopped before its first row was kept, so the next start's rows (another
        # --context-cache-gib) were merged under the first start's setting, and resumes were checked against it.
        spec = json.loads(self.plan().read_text())
        root = Path(spec["runs"][0]["samples"][0]["output_root"])
        from scripts.adaeval_pool_worker import cache_task_data

        cache_task_data()

        def manifest():
            return json.loads((root / "run_manifest.json").read_text())

        POOL.prepare(spec, CACHED, {})
        self.assertEqual(manifest()["context_cache_gib"], 8.0)
        unit = POOL.prepare(spec, BATCHED, {})[0].samples[0].units[0]
        self.assertNotIn("context_cache_gib", manifest())
        unit.checkpoint.write_text(_row("vstar_0"))
        with self.assertRaisesRegex(ValueError, "context_cache_gib"):
            POOL.prepare(spec, CACHED, {})
        self.assertNotIn("context_cache_gib", manifest())
        POOL.prepare(spec, BATCHED, {})  # the rows' own setting resumes

    def test_rows_under_a_continuation_manifest_only_are_checked(self):
        # A sharded run of some --shard-indices writes only continuation_manifest.json; the pool used to write its
        # own run_manifest.json next to such rows without checking them.
        spec = json.loads(self.plan().read_text())
        root = Path(spec["runs"][0]["samples"][0]["output_root"])
        from scripts.adaeval_pool_worker import cache_task_data

        cache_task_data()
        unit = POOL.prepare(spec, CACHED, {})[0].samples[0].units[0]
        (root / "run_manifest.json").rename(root / "continuation_manifest.json")  # the same settings are checked
        unit.checkpoint.write_text(_row("vstar_0"))
        with self.assertRaisesRegex(ValueError, "context_cache_gib"):
            POOL.prepare(spec, BATCHED, {})
        self.assertFalse((root / "run_manifest.json").exists())
        (root / "continuation_manifest.json").unlink()
        with self.assertRaisesRegex(ValueError, "no protocol manifest"):
            POOL.prepare(spec, CACHED, {})


# Under FAKE_RULE=mod5 question i is first right in sample (4 - i) % 5 (seeds 100 + j).
FIRST_RIGHT = {idx: (4 - index) % 5 for index, idx in enumerate(IDS)}


class PoolEarlyStopTests(PoolFixture):
    """pass@8 with early stopping, with and without speculative samples on idle workers."""

    def setUp(self):
        super().setUp()
        self.rule = mock.patch.dict("os.environ", {"FAKE_RULE": "mod5"})
        self.rule.start()
        self.pass_dir = self.root / "es" / "pass8"
        sample0 = self.root / "pass1.json"
        sample0.write_text(json.dumps({"unit_seconds": 20, "runs": [{
            "name": "es", "checkpoint": "/fake/es/model.safetensors", "seconds_per_question": 1,
            "samples": [{"output_root": str(self.pass_dir / "sample_0"), "sampling_seed": 100}]}]}))
        _, code = self.run_pool(sample0)
        self.assertEqual(code, 0)

    def tearDown(self):
        self.rule.stop()
        super().tearDown()

    def plan(self, speculate=True, group=None):
        path = self.root / "plan_es.json"
        run = {"name": "es", "checkpoint": "/fake/es/model.safetensors", "seconds_per_question": 1, "samples": [],
               "early_stop": {"k": 8, "pass_dir": str(self.pass_dir), "seed0": 100, "score_key": "score",
                              "speculate": speculate}}
        if group:  # questions decoded together: units of up to `group` questions of one sample
            run["runner_options"] = ["--batch-size", str(group), "--batched-generation"]
        path.write_text(json.dumps({"unit_seconds": 20, "runs": [run]}))
        return path

    def assert_pass_k(self, runs, group=1):
        for j in range(8):
            sample = self.pass_dir / f"sample_{j}"
            expected = [idx for idx in IDS if FIRST_RIGHT[idx] >= j]
            if not expected:
                self.assertFalse((sample / "summary.json").exists(), sample)
                continue
            merged = [json.loads(l)["results"]["idx"] for l in (sample / "vstar.checkpoint.jsonl").read_text().splitlines()]
            self.assertEqual(merged, expected, sample)
            if j:
                held = [json.loads((p / "config.json").read_text())["pool_sample_ids"] for p in sample.glob("shard_*")]
                self.assertEqual(sorted(q for ids in held for q in ids), sorted(expected), sample)
                self.assertTrue(all(1 <= len(ids) <= group for ids in held), (sample, held))
                if group == 1:
                    self.assertEqual(len(held), len(expected), sample)
                self.assertEqual((self.pass_dir / f"sample_{j}_ids.txt").read_text().strip(), ",".join(expected))
        run = runs[0]
        self.assertEqual({q: s.index(True) for q, s in run.scores.items()}, FIRST_RIGHT)

    def test_speculation_fills_idle_workers_and_keeps_pass_k(self):
        runs, code = self.run_pool(self.plan())
        self.assertEqual(code, 0)
        self.assert_pass_k(runs)
        events = self.pool_events()
        speculated = [e for e in events if e["event"] == "speculate"]
        self.assertTrue(speculated)
        # A speculative sample is never one a question cannot reach in the merged result unless it was dropped.
        dropped = list(self.pass_dir.glob("sample_*/dropped_shard_*"))
        self.assertEqual(len(dropped), runs[0].dropped)
        self.assertEqual(len([e for e in events if e["event"] == "dropped"]), runs[0].dropped)
        for path in dropped:
            question = json.loads((path / "config.json").read_text())["pool_sample_ids"][0]
            self.assertGreater(int(path.parent.name.split("_")[1]), FIRST_RIGHT[question])
        # A rerun finds nothing to do.
        before = len(self.units_log())
        runs, code = self.run_pool(self.plan())
        self.assertEqual(code, 0)
        self.assertEqual(len(self.units_log()), before)

    def test_without_speculation_the_same_samples_are_merged(self):
        runs, code = self.run_pool(self.plan(speculate=False))
        self.assertEqual(code, 0)
        self.assert_pass_k(runs)
        names = [e["event"] for e in self.pool_events()]
        self.assertNotIn("speculate", names)
        self.assertFalse(list(self.pass_dir.glob("sample_*/dropped_shard_*")))

    def test_resume_scores_out_of_order_samples_and_drops_the_needless(self):
        from scripts.adaeval_pool_worker import cache_task_data

        cache_task_data()
        options = ["--mode", "unified", "--tool-prompt-protocol", "four_mode_0917",
                   "--base-model-path", "/fake/base", "--batch-size", "2", "--do-sample", "--temperature", "1.0"]
        spec = json.loads(self.plan().read_text())
        run = POOL.prepare(spec, options, {})[0]

        def answer(unit, right):
            idx = next(iter(unit.expected_ids))
            number = int(idx.split("_")[1])
            letter = "ABCD"[number % 4] if right else "ABCD"[(number + 1) % 4]
            unit.checkpoint.write_text(json.dumps({"task_name": "vstar", "model_name": "thinkmorph_bagel", "results": {
                "idx": idx, "results": {"final_answer": f"<answer>{letter}</answer>", "model_response": [letter],
                                        "event_trace": []}}}) + "\n")

        units = {next(iter(u.expected_ids)): u for u in run.samples[1].units}
        answer(units["vstar_3"], True)                                                    # vstar_3 right in sample 1
        answer(POOL.add_early_stop_unit(run, run.samples[2], ["vstar_3"], True), False)   # needless now
        answer(POOL.add_early_stop_unit(run, run.samples[2], ["vstar_0"], True), False)   # ahead of its sample 1
        run = POOL.prepare(spec, options, {})[0]
        self.assertEqual(run.scores["vstar_3"], [False, True])
        self.assertEqual(run.scores["vstar_0"], [False])
        self.assertEqual(run.results["vstar_0"], {0: False, 2: False})
        self.assertEqual(len(list((self.pass_dir / "sample_2").glob("dropped_shard_*"))), 1)
        self.assertEqual(run.samples[2].unit_ids, {"vstar_0"})
        self.assertEqual([u.state for u in run.samples[2].units], ["done"])
        runs, code = self.run_pool(self.plan())
        self.assertEqual(code, 0)
        self.assert_pass_k(runs)

    def test_grouped_units_keep_pass_k(self):
        """With --batched-generation and batch 4, later samples queue into units of up to 4 questions."""
        for speculate in (False, True):
            with self.subTest(speculate=speculate):
                for path in list(self.pass_dir.glob("sample_*")):
                    if path.name != "sample_0":
                        subprocess.run(["rm", "-rf", str(path)], check=True)
                for path in self.pass_dir.glob("sample_*_ids.txt"):
                    if path.name != "sample_0_ids.txt":
                        path.unlink()
                runs, code = self.run_pool(self.plan(speculate=speculate, group=4))
                self.assertEqual(code, 0)
                self.assertEqual(runs[0].group, 4)
                self.assert_pass_k(runs, group=4)
                sizes = [len(json.loads((p / "config.json").read_text())["pool_sample_ids"])
                         for p in self.pass_dir.glob("sample_*/shard_*") if p.parent.name != "sample_0"]
                self.assertGreater(max(sizes), 1)
                runs, code = self.run_pool(self.plan(speculate=speculate, group=4))  # a rerun has nothing to do
                self.assertEqual(code, 0)

    def test_decode_sample_0_in_the_same_pool_keeps_pass_k(self):
        """"decode_sample_0": the early-stop run decodes the pass@1 itself, in grouped units, with the same rows."""
        reference = (self.pass_dir / "sample_0" / "vstar.checkpoint.jsonl").read_text()
        subprocess.run(["rm", "-rf", str(self.pass_dir)], check=True)
        (self.pass_dir / "sample_0").mkdir(parents=True)
        path = self.plan(group=4)
        spec = json.loads(path.read_text())
        spec["runs"][0]["early_stop"]["decode_sample_0"] = True
        path.write_text(json.dumps(spec))
        runs, code = self.run_pool(path)
        self.assertEqual(code, 0)
        self.assert_pass_k(runs, group=4)
        self.assertEqual((self.pass_dir / "sample_0" / "vstar.checkpoint.jsonl").read_text(), reference)
        held = [json.loads((p / "config.json").read_text())["pool_sample_ids"]
                for p in (self.pass_dir / "sample_0").glob("shard_*")]
        self.assertEqual(sorted(q for ids in held for q in ids), sorted(IDS))
        self.assertTrue(all(1 <= len(ids) <= 4 for ids in held), held)
        before = len(self.units_log())
        runs, code = self.run_pool(path)  # a rerun has nothing to do
        self.assertEqual(code, 0)
        self.assertEqual(len(self.units_log()), before)

    def test_dropping_one_question_of_a_grouped_unit_keeps_the_others(self):
        from scripts.adaeval_pool_worker import cache_task_data

        cache_task_data()
        options = ["--mode", "unified", "--tool-prompt-protocol", "four_mode_0917",
                   "--base-model-path", "/fake/base", "--batch-size", "4", "--batched-generation",
                   "--do-sample", "--temperature", "1.0"]
        run = POOL.prepare(json.loads(self.plan().read_text()), options, {})[0]
        self.assertEqual(run.group, 4)
        unit = POOL.add_early_stop_unit(run, run.samples[3], ["vstar_0", "vstar_1"], True)
        rows = []
        for idx in ("vstar_0", "vstar_1"):
            rows.append(json.dumps({"task_name": "vstar", "model_name": "thinkmorph_bagel", "results": {
                "idx": idx, "results": {"final_answer": "<answer>A</answer>", "model_response": ["A"],
                                        "event_trace": []}}}))
        unit.checkpoint.write_text("".join(r + "\n" for r in rows))
        unit.state = "running"
        POOL.drop_question(run, unit, "vstar_0")                      # an earlier sample of vstar_0 was right
        self.assertEqual(unit.expected_ids, frozenset({"vstar_1"}))
        self.assertFalse(unit.dropped)
        unit.state = "done"
        POOL.settle_ended_unit(run, unit)
        kept = [json.loads(l)["results"]["idx"] for l in unit.checkpoint.read_text().splitlines()]
        self.assertEqual(kept, ["vstar_1"])
        aside = [json.loads(l)["results"]["idx"] for l in (unit.checkpoint.parent / "dropped_rows.jsonl").read_text().splitlines()]
        self.assertEqual(aside, ["vstar_0"])
        self.assertEqual(json.loads(unit.config.read_text())["pool_sample_ids"], ["vstar_1"])
        self.assertNotIn("vstar_0", run.samples[3].unit_ids)

    def test_an_early_stop_sample_without_rows_leaves_the_settings_to_the_next_start(self):
        from scripts.adaeval_pool_worker import cache_task_data

        cache_task_data()
        spec = json.loads(self.plan().read_text())
        manifest = self.pass_dir / "sample_1" / "run_manifest.json"
        POOL.prepare(spec, CACHED, {})
        self.assertEqual(json.loads(manifest.read_text())["context_cache_gib"], 8.0)
        unit = POOL.prepare(spec, BATCHED, {})[0].samples[1].units[0]
        self.assertNotIn("context_cache_gib", json.loads(manifest.read_text()))
        unit.checkpoint.write_text(_row(min(unit.expected_ids)))
        with self.assertRaisesRegex(ValueError, "context_cache_gib"):
            POOL.prepare(spec, CACHED, {})
        self.assertNotIn("context_cache_gib", json.loads(manifest.read_text()))


VSP_IDS = [f"vsp_nav_{index}" for index in range(4)] + [f"vsp_verify_{index}" for index in range(4)]
VSP_OPTIONS = [
    "--mode", "unified", "--tasks", "vsp", "--tool-prompt-protocol", "frozen_lake_1001",
    "--tool-selection", "Point,Draw2DPath", "--required-online-tools", "Point",
    "--base-model-path", "/fake/base", "--batch-size", "2", "--do-sample", "--temperature", "1.0",
]


def _fake_vsp_data():
    # S F / F G: R,D reaches the goal. Verify answers alternate Yes / No.
    rows = []
    for index, idx in enumerate(VSP_IDS):
        navigation = "nav" in idx
        rows.append({
            "idx": idx,
            "image": Image.new("RGB", (8, 8)),
            "text": "Answer with the move sequence, for example L,R,U,D." if navigation else "Answer with Yes or No.",
            "answer": "R,D" if navigation else ("Yes", "No")[index % 2],
            "task_type": "navigation" if navigation else "verify",
            "level": 2,
            "map_text_list": ["SF", "FG"],
        })
    return rows


class PoolVspTests(unittest.TestCase):
    """The same pool on AdaEval-VSP under the Frozen Lake 10-01 protocol."""

    def setUp(self):
        self.patches = [
            mock.patch.object(vsp_task, "load_data_function", _fake_vsp_data),
            mock.patch.object(tasks_module, "get_task_functions", tasks_module.get_task_functions),
            mock.patch.object(evaluator_module, "get_task_functions", evaluator_module.get_task_functions),
        ]
        for patch in self.patches:
            patch.start()
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.worker = self.root / "fake_worker.py"
        self.worker.write_text(FAKE_WORKER)
        self.env = mock.patch.dict(
            "os.environ",
            {"POOL_SCRIPTS": str(REPO_ROOT / "scripts"), "FAKE_IDS": ",".join(VSP_IDS),
             "FAKE_LOG": str(self.root / "units.jsonl"), "ADAEVAL_VSP_QUESTION_FORMAT": "neutral",
             "ADAEVAL_VSP_DATASET": "/fake/AdaEval-VSP"},
        )
        self.env.start()
        from scripts.adaeval_pool_worker import cache_task_data

        cache_task_data()

    def tearDown(self):
        self.env.stop()
        for patch in reversed(self.patches):
            patch.stop()
        self.directory.cleanup()

    def plan(self):
        path = self.root / "plan.json"
        path.write_text(json.dumps({"unit_seconds": 4, "runs": [{
            "name": "frozen_lake",
            "checkpoint": "/fake/frozen_lake/model.safetensors",
            "seconds_per_question": 1,
            "samples": [{"output_root": str(self.root / "vsp/pass1_step_7/sample_0"), "sampling_seed": 20260924}],
        }]}))
        return path

    def test_pass1_is_evaluated_with_one_worker_on_the_point_gpu(self):
        options = POOL.parse_args([
            "--plan", str(self.plan()), "--gpus", "0,1", "--workers-per-gpu", "2", "--single-worker-gpus", "0",
            "--log-dir", str(self.root / "logs"), "--job-tag", "test",
            "--python-bin", sys.executable, "--worker-script", str(self.worker),
            "--load-seconds", "0.5", "--progress-interval", "1", "--", *VSP_OPTIONS,
        ])
        runs = POOL.prepare(json.loads(options.plan.read_text()), options.runner_options, {"job_tag": "test"})
        pool = POOL.Pool(runs, options)
        self.assertEqual(sorted(slot.label for slot in pool.slots), ["gpu0s0", "gpu1s0", "gpu1s1"])
        self.assertEqual(pool.run(), 0)

        sample = self.root / "vsp/pass1_step_7/sample_0"
        self.assertEqual(sorted(p.name for p in sample.glob("shard_*/*.checkpoint.jsonl")),
                         ["vsp.checkpoint.jsonl"] * 2)
        merged = (sample / "vsp.checkpoint.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(l)["results"]["idx"] for l in merged], VSP_IDS)
        summary = json.loads((sample / "summary.json").read_text())
        self.assertEqual(summary["tasks"], ["vsp"])
        self.assertEqual(summary["tool_prompt_protocol"], "frozen_lake_1001")
        self.assertEqual(summary["system_prompt_sha256"], FROZEN_LAKE_1001_PROMPT_SHA256)
        self.assertEqual(summary["vsp_question_format"], "neutral")
        self.assertEqual(summary["vsp_dataset"], "/fake/AdaEval-VSP")
        self.assertEqual(summary["decoding"]["sampling_seed"], 20260924)
        metrics = summary["metrics"][0]
        self.assertEqual(metrics["task_name"], "vsp")
        self.assertEqual(metrics["strict_overall_accuracy"], 0.75)  # 4 routes + 2 of 4 verify answers
        self.assertEqual(metrics["task_results"]["navigation"]["strict_correct"], 4)
        self.assertEqual(metrics["task_results"]["verify"]["strict_correct"], 2)
        self.assertEqual(metrics["navigation_thinkmorph_rule"]["overall"]["correct"], 4)
        spawned = {e["slot"] for e in map(json.loads, (self.root / "logs/test-pool-events.jsonl").read_text().splitlines())
                   if e["event"] == "spawn"}
        self.assertNotIn("gpu0s1", spawned)

    def test_protocol_and_task_must_match(self):
        spec = json.loads(self.plan().read_text())
        four_mode = ["--mode", "unified", "--tasks", "vsp", "--tool-prompt-protocol", "four_mode_0917",
                     "--base-model-path", "/fake/base", "--do-sample", "--temperature", "1.0"]
        with self.assertRaisesRegex(ValueError, "evaluates --tasks vstar"):
            POOL.prepare(spec, four_mode, {})
        # The runner's own guards apply to pool runs too: sampled decoding only,
        # and frozen_lake_1001 with its question wording and the Point backend.
        greedy = [option for option in VSP_OPTIONS if option not in ("--do-sample", "--temperature", "1.0")]
        with self.assertRaises(SystemExit):
            POOL.prepare(spec, greedy, {})
        with mock.patch.dict("os.environ", {"ADAEVAL_VSP_QUESTION_FORMAT": "original"}), \
                self.assertRaises(SystemExit):
            POOL.prepare(spec, VSP_OPTIONS, {})
        no_point = [option for option in VSP_OPTIONS if option not in ("--required-online-tools", "Point")]
        with self.assertRaises(SystemExit):
            POOL.prepare(spec, no_point, {})
        self.assertFalse((self.root / "vsp").exists())

    def test_single_worker_gpus_must_be_pool_gpus(self):
        with self.assertRaises(SystemExit):
            POOL.parse_args(["--plan", "p", "--gpus", "0,1", "--single-worker-gpus", "2",
                             "--log-dir", str(self.root / "logs"), "--job-tag", "t", "--", *VSP_OPTIONS])


class CheckpointLineTests(unittest.TestCase):
    def test_unicode_line_separators_inside_rows_do_not_split_them(self):
        # 2026-10-03: a sampled answer held a raw U+2028; splitlines() cut its
        # row in two and the pool stopped with a JSONDecodeError.
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "vstar.checkpoint.jsonl"
            rows = [
                {"results": {"idx": "q1", "results": {"model_response": ["a b\x85c"], "final_answer": "A"}}},
                {"results": {"idx": "q2", "results": {"model_response": ["x <response>GENERATION_ERROR"],
                                                      "final_answer": "GENERATION_ERROR"}}},
            ]
            checkpoint.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            unit = mock.Mock(checkpoint=checkpoint, expected_ids={"q1", "q2"})
            self.assertEqual(POOL.finished_ids(checkpoint), {"q1", "q2"})
            self.assertEqual(POOL.take_generation_errors(unit, {"note": 1}), 1)
            kept = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").split("\n") if line]
            self.assertEqual(kept, rows[:1])


if __name__ == "__main__":
    unittest.main()
