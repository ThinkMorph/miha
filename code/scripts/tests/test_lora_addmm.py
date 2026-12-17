"""lora_addmm.py: inside its scope a plain LoRA layer adds lora_A(x) @ lora_B.T * scaling into the base output with
one addmm_, to the rounding of one fused add; every case it does not cover runs peft's own forward, bit for bit. Off
installs nothing; the first scope of a process that ends without an error prints its count of addmm forwards once;
TextDecoder.step opens the scope when its inferencer's lora_addmm is set.

Runs on CPU with peft (after ThinkMorph-Pro's tests/models/bagel/test_lora_addmm.py).
"""

import contextlib
import io
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import torch
from torch import nn

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "ThinkMorph"))
sys.path.insert(1, str(CODE_ROOT / "AdaReasoner"))  # inferencer's prompt_protocol imports tool_server

from modeling.bagel import lora_addmm  # noqa: E402

try:
    from peft import LoraConfig, inject_adapter_in_model
    from peft.tuners.lora.layer import Linear as LoraLinear
except ImportError:
    LoraLinear = None


class _Net(nn.Module):
    def __init__(self, d=32, h=48):
        super().__init__()
        self.q, self.up, self.down = nn.Linear(d, d), nn.Linear(d, h), nn.Linear(h, d)

    def forward(self, x):
        return self.down(torch.relu(self.up(self.q(x))))


def _layers(net):
    return [m for m in net.modules() if isinstance(m, LoraLinear)]


def _lora(dtype=torch.float32, adapters=("default",), lora_dtype=None, **config):
    torch.manual_seed(0)
    net = _Net()
    for name in adapters:
        inject_adapter_in_model(LoraConfig(r=4, lora_alpha=8, target_modules=["q", "up", "down"], **config), net,
                                adapter_name=name)
    net = net.to(dtype=dtype)
    for m in _layers(net):
        for b in m.lora_B.values():
            nn.init.normal_(b.weight, std=0.5)  # peft starts B at zero: the product would add nothing
        if lora_dtype is not None:
            m.lora_A.to(lora_dtype)
            m.lora_B.to(lora_dtype)
        if len(adapters) > 1:
            m.set_adapter(list(adapters))
    return net.eval()


def _x(dtype=torch.float32):
    torch.manual_seed(1)
    return torch.randn(2, 5, 32).to(dtype)


# the cases the addmm cannot follow: (LoraConfig options, what to do to the layers, how to call)
UNCOVERED = {
    "outside the scope": ({}, None, None),
    "grad": ({}, None, None),
    "dropout": ({"lora_dropout": 0.1}, None, None),
    "dora": ({"use_dora": True}, None, None),
    "lora bias": ({"lora_bias": True}, None, None),
    "merged": ({}, lambda m: m.merge(), None),
    "disabled": ({}, lambda m: m.enable_adapters(False), None),
    "adapter_names": ({}, None, "adapter_names"),
    "float32 LoRA in a bf16 layer": ({}, None, None),
}


@unittest.skipIf(LoraLinear is None, "needs peft")
class LoraAddmmTests(unittest.TestCase):
    def setUp(self):
        self.peft_forward = lora_addmm._PEFT.get("forward", LoraLinear.forward)
        self.restore()
        self.out = io.StringIO()
        self.quiet = contextlib.redirect_stdout(self.out)
        self.quiet.__enter__()

    def tearDown(self):
        self.quiet.__exit__(None, None, None)
        self.restore()

    def restore(self):
        """peft's own forward installed, the stats at zero and no first scope printed."""
        LoraLinear.forward = self.peft_forward
        lora_addmm._PEFT.clear()
        lora_addmm.STATS["addmm"] = 0
        lora_addmm._FIRST.clear()

    def test_off_installs_nothing_and_install_is_once(self):
        net, x = _lora(), _x()
        with torch.no_grad(), lora_addmm.scope(False):
            self.assertFalse(lora_addmm.active())
            net(x)
        self.assertFalse(lora_addmm._PEFT)
        self.assertIsNot(LoraLinear.forward, lora_addmm._forward)
        self.assertEqual(self.out.getvalue(), "")  # off prints nothing
        lora_addmm.install()
        lora_addmm.install()
        self.assertIs(LoraLinear.forward, lora_addmm._forward)
        self.assertIs(lora_addmm._PEFT["forward"], self.peft_forward)

    def test_the_scope_is_active_only_inside_also_after_an_error(self):
        with lora_addmm.scope(True):
            self.assertTrue(lora_addmm.active())
        self.assertFalse(lora_addmm.active())
        with self.assertRaises(KeyError):
            with lora_addmm.scope(True):
                raise KeyError("inside")
        self.assertFalse(lora_addmm.active())

    def test_the_first_scope_of_a_process_prints_its_addmm_forwards_once(self):
        for lora_dtype, line in ((None, "3 LoRA layer forwards took the addmm path\n"),
                                 (torch.float32, "0 LoRA layer forwards took the addmm path (none:")):
            with self.subTest(lora_dtype=lora_dtype):
                self.restore()
                self.out.seek(0)
                self.out.truncate()
                net, x = _lora(torch.bfloat16, lora_dtype=lora_dtype), _x(torch.bfloat16)
                with torch.no_grad():
                    for _ in range(2):
                        with lora_addmm.scope(True):
                            net(x)
                out = self.out.getvalue()
                self.assertEqual(out.count("[lora_addmm]"), 1)  # the first scope only
                self.assertIn(line, out)

    def test_a_first_scope_that_raises_prints_nothing_and_the_next_one_reports(self):
        net, x = _lora(torch.bfloat16), _x(torch.bfloat16)
        with torch.no_grad():
            with self.assertRaises(KeyError):
                with lora_addmm.scope(True):
                    net(x)
                    raise KeyError("a failed step")
            self.assertEqual((self.out.getvalue(), lora_addmm._FIRST), ("", {}))
            with lora_addmm.scope(True):
                net(x)
        out = self.out.getvalue()
        self.assertEqual(out.count("[lora_addmm]"), 1)
        self.assertIn("3 LoRA layer forwards took the addmm path\n", out)  # its own forwards, not the failed one's

    def test_inside_the_scope_the_sum_matches_peft_to_rounding(self):
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 3e-2)):
            for adapters in (("default",), ("default", "second")):
                with self.subTest(dtype=dtype, adapters=len(adapters)):
                    self.restore()
                    net, x = _lora(dtype, adapters=adapters), _x(dtype)
                    with torch.no_grad():
                        reference = net(x)
                        with lora_addmm.scope(True):
                            fast = net(x)
                    self.assertEqual(lora_addmm.STATS["addmm"], 3 * len(adapters))  # every layer and adapter
                    self.assertEqual((fast.dtype, fast.shape), (reference.dtype, reference.shape))
                    scale = float(reference.float().abs().max())
                    diff = float((fast.float() - reference.float()).abs().max())
                    self.assertLessEqual(diff, tol * max(scale, 1.0))
                    for m in _layers(net):
                        m.enable_adapters(False)
                    with torch.no_grad():
                        effect = float((reference.float() - net(x).float()).abs().max())
                    self.assertGreater(effect, 3 * tol * max(scale, 1.0))  # a dropped update would fail the bound

    def test_every_case_it_does_not_cover_is_peft_bit_for_bit(self):
        for case, (config, change, call) in UNCOVERED.items():
            with self.subTest(case=case):
                self.restore()
                runs = []
                for on in (False, True):  # off: peft's forward, nothing installed; on: installed, in the scope
                    if on:
                        lora_addmm.install()
                    lora_dtype = torch.float32 if case.startswith("float32") else None
                    net, x = _lora(torch.bfloat16, lora_dtype=lora_dtype, **config), _x(torch.bfloat16)
                    if change is not None:
                        for m in _layers(net):
                            change(m)
                    grad = case == "grad"
                    with torch.set_grad_enabled(grad), lora_addmm.scope(on and case != "outside the scope"):
                        if call == "adapter_names":
                            y = _layers(net)[0](x, adapter_names=["default"] * len(x))
                        else:
                            y = net(x)
                    grads = []
                    if grad:
                        y.float().sum().backward()
                        grads = [p.grad.clone() for p in net.parameters() if p.grad is not None]
                        y = y.detach()
                    runs.append((y, grads))
                (off, off_grads), (on, on_grads) = runs
                self.assertTrue(torch.equal(on, off))
                self.assertEqual(len(on_grads), len(off_grads))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(on_grads, off_grads)))
                self.assertEqual(lora_addmm.STATS["addmm"], 0)

    def test_a_flat_input_and_a_single_row(self):
        net = _lora()
        for x in (torch.randn(32), torch.randn(1, 32)):
            with torch.no_grad():
                reference = net(x)
                with lora_addmm.scope(True):
                    fast = net(x)
            self.assertEqual(fast.shape, reference.shape)
            self.assertTrue(torch.allclose(fast, reference, atol=1e-5))
        self.assertEqual(lora_addmm.STATS["addmm"], 6)

    def test_a_graph_capture_outside_recording_runs_peft(self):
        """On a CUDA stream being captured, only recording() lets a layer take the addmm path (CPU: never)."""
        net, x = _lora(), _x()
        capturing = torch.cuda.is_current_stream_capturing
        torch.cuda.is_current_stream_capturing = lambda: True
        available = torch.cuda.is_available
        torch.cuda.is_available = lambda: True
        try:
            with torch.no_grad():
                reference = net(x)
                with lora_addmm.scope(True):
                    self.assertTrue(torch.equal(net(x), reference))
                    self.assertEqual(lora_addmm.STATS["addmm"], 0)
                    with lora_addmm.recording():
                        net(x)
                    self.assertEqual(lora_addmm.STATS["addmm"], 3)
        finally:
            torch.cuda.is_current_stream_capturing = capturing
            torch.cuda.is_available = available

    def test_text_decoder_steps_open_the_scope_when_the_inferencer_asks(self):
        import inferencer

        seen = []

        def step():
            seen.append(lora_addmm.active())
            return [("k", [5, 6], "eos")]

        for owner in (SimpleNamespace(lora_addmm=False), SimpleNamespace(lora_addmm=True), SimpleNamespace()):
            owner._decoded_text = lambda ids: " ".join(map(str, ids))
            decoder = inferencer.TextDecoder.__new__(inferencer.TextDecoder)
            decoder.inferencer, decoder.decoder = owner, SimpleNamespace(step=step)
            self.assertEqual(decoder.step(), [("k", "5 6", "eos")])
        self.assertEqual(seen, [False, True, False])  # an inferencer without the attribute is off
        self.assertFalse(lora_addmm.active())
        self.assertIs(inferencer.InterleaveInferencer(None, None, None, None, None, {}).lora_addmm, False)


if __name__ == "__main__":
    unittest.main()
