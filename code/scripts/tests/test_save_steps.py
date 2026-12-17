"""--save_steps: checkpoints only at chosen steps (and at the end of a run), validation at every boundary.

DecisionTest executes the trainer's own should_validate / should_save assignments; RetentionTest drives
retain_last_and_best_checkpoints on a temporary checkpoint directory. No model is loaded.
"""
import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

THINKMORPH = Path(__file__).resolve().parents[2] / "ThinkMorph"
if str(THINKMORPH) not in sys.path:
    sys.path.insert(0, str(THINKMORPH))

from train.train_utils import retain_last_and_best_checkpoints  # noqa: E402

TRAINER = THINKMORPH / "train/pretrain_unified_navit.py"


def decision():
    tree = ast.parse(TRAINER.read_text())
    names = ("at_end", "should_validate", "should_save")
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assign) and len(node.targets) == 1
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names]
    assert [n.targets[0].id for n in nodes] == list(names), [n.targets[0].id for n in nodes]
    return compile(ast.Module(body=nodes, type_ignores=[]), "trainer_save_decision", "exec")


class DecisionTest(unittest.TestCase):
    def run_steps(self, save_steps, total=2820, every=188):
        code, saved, validated = decision(), [], []
        for step in range(1, total + 1):
            env = dict(completed_steps=step, save_steps=save_steps,
                       training_args=SimpleNamespace(save_at_end=True, total_steps=total, save_every=every))
            exec(code, env)
            if env["should_validate"]:
                validated.append(step)
            if env["should_save"]:
                saved.append(step)
        return saved, validated

    def test_default_saves_every_epoch(self):
        saved, validated = self.run_steps(set())
        self.assertEqual(saved, validated)
        self.assertEqual(len(saved), 15)

    def test_chosen_epochs_only(self):
        saved, validated = self.run_steps({2820})
        self.assertEqual(saved, [2820])
        self.assertEqual(len(validated), 15)

    def test_interrupted_run_saves_its_end(self):
        # A runner that fits 12 of 15 epochs trains with total_steps = 12 x 188 and must be able to resume.
        saved, validated = self.run_steps({2820}, total=2256)
        self.assertEqual(saved, [2256])
        self.assertEqual(len(validated), 12)

    def test_off_boundary_step(self):
        saved, _ = self.run_steps({1000, 2820})
        self.assertEqual(saved, [1000, 2820])


class RetentionTest(unittest.TestCase):
    def test_chosen_steps_survive_and_resume_points_go(self):
        with tempfile.TemporaryDirectory() as tmp:
            def save(step):
                os.makedirs(os.path.join(tmp, f"{step:07d}"))
                Path(tmp, f"{step:07d}", "model.safetensors").write_text("w")
            for step in (376, 564):
                save(step)
            retain_last_and_best_checkpoints(tmp, 564, 376, 0.6, protected_steps={940})
            save(940)
            retain_last_and_best_checkpoints(tmp, 940, 376, 0.6, protected_steps={940, 1880})
            self.assertEqual(sorted(d for d in os.listdir(tmp) if d.isdigit()), ["0000376", "0000940"])
            save(1504)   # end of an interrupted invocation: not chosen, but last
            retain_last_and_best_checkpoints(tmp, 1504, 376, 0.6, protected_steps={940, 1880})
            save(1880)
            retain_last_and_best_checkpoints(tmp, 1880, 376, 0.6, protected_steps={940, 1880})
            self.assertEqual(sorted(d for d in os.listdir(tmp) if d.isdigit()), ["0000376", "0000940", "0001880"])
            self.assertEqual(os.readlink(os.path.join(tmp, "last")), "0001880")


if __name__ == "__main__":
    unittest.main()
