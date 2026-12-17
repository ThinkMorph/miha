"""CPU fault injection: test evidence, not just log-message strings."""
import contextlib
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from scripts import adaeval_diagnostics as diag

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/adaeval_diagnostics.py"
WORKERS = "AdaReasoner/tool_server/tool_workers/online_workers"


@contextlib.contextmanager
def http_service(status=200, models=("Point",), malformed=False):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            data = {"models": list(models), "address": address, "model_names": list(models)}
            body = b"bad-json" if malformed else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    address = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield address
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {"ADAEVAL_DIAGNOSTIC_DIR": str(self.directory / "diagnostics"),
                                         "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def records(self):
        return [json.loads(line) for line in (self.directory / "diagnostics/events.jsonl").read_text().splitlines()]

    def test_http_success_records_status_attempt_and_timing(self):
        with http_service() as address:
            self.assertEqual(diag.probe("controller", address, 3), 0)
        records = self.records()
        self.assertEqual(records[-1]["event"], "probe_success")
        self.assertEqual(records[-1]["attempt"], 3)
        self.assertGreaterEqual(records[-1]["elapsed_seconds"], 0)
        self.assertEqual(records[-2]["http_status"], 200)

    def test_probe_records_the_service_process_not_only_probe_pid(self):
        with http_service() as address:
            self.assertEqual(diag.probe("controller", address, 1, [os.getpid()]), 0)
        state = self.records()[0]["service_processes"][0]
        self.assertEqual(state["pid"], os.getpid())
        self.assertTrue(state["exists"])

    def test_http_500_has_traceback_and_category(self):
        with http_service(status=500) as address:
            self.assertEqual(diag.probe("controller", address, 1), 1)
        failure = self.records()[-1]
        self.assertEqual(failure["category"], "http_status_error")
        self.assertIn("HTTPError", failure["traceback"])
        self.assertEqual(failure["step"], "list_models")

    def test_connection_refused_not_silenced(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.assertEqual(diag.probe("controller", f"http://127.0.0.1:{port}", 1), 1)
        self.assertEqual(self.records()[-1]["category"], "connection_refused")

    def test_proxy_behavior_is_not_silently_fixed(self):
        with http_service() as address, patch.dict(os.environ, {
            "http_proxy": "http://127.0.0.1:1", "HTTP_PROXY": "http://127.0.0.1:1",
            "NO_PROXY": "", "no_proxy": "",
        }):
            self.assertEqual(diag.probe("controller", address, 1), 1)
        self.assertEqual(self.records()[-1]["category"], "proxy_error")

    def test_point_missing_registration_is_distinct(self):
        with http_service(models=()) as address:
            self.assertEqual(diag.probe("point", address, 1), 1)
        self.assertEqual(self.records()[-1]["category"], "point_not_registered")

    def test_point_success_checks_worker_status(self):
        with http_service() as address:
            self.assertEqual(diag.probe("point", address, 1), 0)
        self.assertEqual(sum(r["event"] == "http_response" for r in self.records()), 3)

    def test_point_invalid_json_records_failing_step(self):
        with http_service(malformed=True) as address:
            self.assertEqual(diag.probe("point", address, 1), 1)
        self.assertIn("JSONDecodeError", self.records()[-1]["traceback"])

    def test_http_timeouts_are_the_original_values(self):
        import requests
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"models":["Point"],"address":"http://127.0.0.1:1"}'
        with patch("requests.post", return_value=response) as post:
            self.assertEqual(diag.probe("point", "http://127.0.0.1:1", 1), 0)
        self.assertEqual([call.kwargs["timeout"] for call in post.call_args_list], [2, 2, 5])

    def test_timeout_exception_has_own_category(self):
        import requests
        with patch("requests.post", side_effect=requests.exceptions.ReadTimeout("read timed out")):
            self.assertEqual(diag.probe("controller", "http://127.0.0.1:1", 1), 1)
        self.assertEqual(self.records()[-1]["category"], "request_timeout")

    def test_bootstrap_keeps_import_error_and_exit_code(self):
        target = self.directory / "broken.py"
        target.write_text("raise RuntimeError('injected import failure')\n")
        result = subprocess.run([sys.executable, str(SCRIPT), "bootstrap", "--label", "test",
                                 "--script", str(target)], capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("python_started", result.stderr)
        self.assertIn("injected import failure", result.stderr)
        self.assertEqual(self.records()[-1]["event"], "python_exception")

    def test_bootstrap_systemexit_preserved(self):
        target = self.directory / "exit7.py"
        target.write_text("raise SystemExit(7)\n")
        result = subprocess.run([sys.executable, str(SCRIPT), "bootstrap", "--label", "test",
                                 "--script", str(target)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(self.records()[-1]["exit_code"], 7)

    def test_process_signal_is_not_rewritten_as_python_success(self):
        target = self.directory / "signal_exit.py"
        target.write_text("import os,signal\nos.kill(os.getpid(), signal.SIGTERM)\n")
        result = subprocess.run([sys.executable, str(SCRIPT), "bootstrap", "--label", "test",
                                 "--script", str(target)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, -15)
        self.assertNotIn("python_main_returned", result.stderr)

    def test_slow_import_produces_stack_without_being_a_failure(self):
        target = self.directory / "slow_import.py"
        target.write_text("import time\ntime.sleep(0.7)\n")
        result = subprocess.run([sys.executable, str(SCRIPT), "bootstrap", "--label", "test",
                                 "--stack-interval", "0.2", "--script", str(target)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0)
        self.assertIn("Timeout", result.stderr)
        self.assertIn("slow_import.py", result.stderr)
        self.assertEqual(self.records()[-1]["event"], "python_main_returned")

    def test_periodic_stack_dumps_are_off_unless_asked_for(self):
        # The periodic dumper walks frames of threads that keep running and can
        # segfault them; a 24h evaluation must not opt into that by default.
        target = self.directory / "slow_default.py"
        target.write_text("import time\ntime.sleep(0.7)\n")
        result = subprocess.run([sys.executable, str(SCRIPT), "bootstrap", "--label", "test",
                                 "--script", str(target)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("Timeout", result.stderr)
        started = next(r for r in self.records() if r["event"] == "python_started")
        self.assertEqual(started["stack_interval"], 0)
        self.assertIn("disabled", started["note"])

    def test_fatal_signal_handler_survives_disabling_periodic_dumps(self):
        # Turning the watchdog off must not cost us the crash traceback, which
        # only runs once the process is already dying.
        target = self.directory / "crash.py"
        target.write_text("import ctypes\nctypes.string_at(0)\n")
        result = subprocess.run([sys.executable, str(SCRIPT), "bootstrap", "--label", "test",
                                 "--script", str(target)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, -11)
        self.assertIn("Fatal Python error", result.stderr)
        self.assertIn("crash.py", result.stderr)

    def test_redacts_credentials_not_just_environment(self):
        value = diag.redact("https://user:password@host/path?token=secret Bearer abc123")
        for secret in ("password", "secret", "abc123"):
            self.assertNotIn(secret, value)

    def test_snapshot_has_observations_not_root_cause_claim(self):
        with patch.object(diag, "capture", return_value={"error": "not available"}):
            diag.snapshot("controller", 1)
        data = json.loads((self.directory / "diagnostics/failure_summary.json").read_text())
        self.assertEqual(data["stage"], "controller")
        self.assertIn("not an automatic root-cause", data["interpretation"])

    def bootstrapped(self, label, state):
        """Record `label` as a live bootstrapped process in the given /proc state.

        `start_ticks` must round-trip so `same_process` holds; this test host has
        no /proc, so the real reading is stubbed for both sides.
        """
        (self.directory / "diagnostics").mkdir(parents=True, exist_ok=True)
        observed = {"pid": os.getpid(), "exists": True, "state": state,
                    "start_ticks": "4242"}
        (self.directory / f"diagnostics/{label}.bootstrap.json").write_text(
            json.dumps({**observed, "label": label, "module": "m", "script": None}))
        return patch.object(diag, "process_state", return_value=observed)

    def test_running_sibling_is_never_asked_for_a_stack(self):
        # A live shard is `R`/`S`. Dumping its threads can segfault it, which is
        # how one shard's crash could take the healthy shard's evidence with it.
        with self.bootstrapped("shard_1", "R"), \
                patch.object(diag, "capture", return_value={}), \
                patch.object(diag.os, "kill", wraps=os.kill) as kill:
            diag.snapshot("evaluation", 1)
        self.assertTrue(all(call.args[1] == 0 for call in kill.call_args_list))
        data = json.loads((self.directory / "diagnostics/failure_summary.json").read_text())
        target = next(p for p in data["processes"] if p["label"] == "shard_1")
        self.assertFalse(target["stack_request"]["sent"])
        self.assertEqual(target["stack_request"]["skipped_because"],
                         "state_R_is_not_stuck")
        self.assertEqual(self.records()[-1]["event"], "stack_request_skipped")

    def test_sleeping_target_is_also_left_alone(self):
        # `S` covers a healthy process merely blocked on a socket, so it does
        # not license the dump either; sample those from outside the process.
        with self.bootstrapped("controller", "S"), \
                patch.object(diag, "capture", return_value={}), \
                patch.object(diag.os, "kill", wraps=os.kill) as kill:
            diag.snapshot("controller", 1)
        self.assertTrue(all(call.args[1] == 0 for call in kill.call_args_list))

    def test_stuck_target_is_still_asked_for_a_stack(self):
        # Uninterruptible sleep: the process cannot leave this on its own, so
        # the dump is worth its risk.
        with self.bootstrapped("point", "D"), \
                patch.object(diag, "capture", return_value={}), \
                patch.object(diag.os, "kill") as kill:
            diag.snapshot("point", 1)
        self.assertIn(signal.SIGUSR1, [call.args[1] for call in kill.call_args_list])
        data = json.loads((self.directory / "diagnostics/failure_summary.json").read_text())
        self.assertTrue(data["processes"][0]["stack_request"]["sent"])
        self.assertEqual(self.records()[-1]["event"], "stack_requested")

    def test_exited_child_is_not_signalled_even_when_its_pid_looks_stuck(self):
        diag.emit("shard_0", "child_exited", target_pid=os.getpid(), exit_code=-11)
        with self.bootstrapped("shard_0", "D"), \
                patch.object(diag, "capture", return_value={}), \
                patch.object(diag.os, "kill", wraps=os.kill) as kill:
            diag.snapshot("evaluation", 1)
        self.assertTrue(all(call.args[1] == 0 for call in kill.call_args_list))
        data = json.loads((self.directory / "diagnostics/failure_summary.json").read_text())
        target = next(p for p in data["processes"] if p["label"] == "shard_0")
        self.assertEqual(target["stack_request"]["skipped_because"], "already_exited")

    def test_no_bootstrap_record_does_not_hide_launched_pid_or_send_signal(self):
        diag.emit("controller", "child_launched", target_pid=os.getpid())
        with patch.object(diag, "capture", return_value={}), patch.object(diag.os, "kill", wraps=os.kill) as kill:
            diag.snapshot("controller", 1)
        data = json.loads((self.directory / "diagnostics/failure_summary.json").read_text())
        self.assertFalse(data['processes'][0]['has_bootstrap_record'])
        self.assertTrue(all(call.args[1] == 0 for call in kill.call_args_list))

    def test_controller_does_not_import_the_vision_dependency_chain(self):
        controller = (ROOT / WORKERS / "controller.py").read_text()
        self.assertIn("online_workers.logging_utils import build_logger", controller)
        self.assertNotIn("online_workers.utils", controller)
        # SERVER_ERROR_MSG must keep the exact wire text clients already see.
        light = (ROOT / WORKERS / "constants.py").read_text()
        heavy = (ROOT / WORKERS / "utils.py").read_text()
        message = "**NETWORK ERROR DUE TO HIGH TRAFFIC. PLEASE REGENERATE OR REFRESH THIS PAGE.**"
        self.assertIn(message, light)
        self.assertIn(message, heavy)

    def test_logging_utils_imports_no_heavy_module_and_keeps_logger_behavior(self):
        probe = (
            "import json, sys, logging\n"
            "from tool_server.tool_workers.online_workers.logging_utils import build_logger\n"
            "real = sys.__stdout__\n"
            "heavy = [m for m in ('torch','supervision','scipy','cv2','PIL') if m in sys.modules]\n"
            "logger = build_logger('controller', 'controller.log')\n"
            "print(json.dumps({'heavy': heavy, 'name': logger.name, 'level': logger.level,\n"
            "                  'stdout': type(sys.stdout).__name__,\n"
            "                  'stderr': type(sys.stderr).__name__,\n"
            "                  'fmt': logging.getLogger().handlers[0].formatter._fmt}), file=real)\n"
        )
        adareasoner = ROOT / "AdaReasoner"
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(adareasoner), str(adareasoner / "tool_server")])}
        result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                                text=True, timeout=60, env=environment, cwd=str(adareasoner))
        self.assertEqual(result.returncode, 0, result.stderr)
        observed = json.loads(result.stdout.strip())
        self.assertEqual(observed["heavy"], [])
        self.assertEqual((observed["name"], observed["level"]), ("controller", logging.INFO))
        self.assertEqual((observed["stdout"], observed["stderr"]),
                         ("StreamToLogger", "StreamToLogger"))
        self.assertEqual(observed["fmt"], "%(asctime)s | %(levelname)s | %(name)s | %(message)s")


# Only fixture services run: no real controller dependencies, checkpoint or GPU.
FAKE_SERVICE = r'''
import argparse, json, os
from http.server import HTTPServer, BaseHTTPRequestHandler
parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int)
args, _ = parser.parse_known_args()
if os.environ.get('INJECT_FAILURE') == os.environ.get('FAKE_ROLE'):
    raise RuntimeError('injected ' + os.environ['FAKE_ROLE'] + ' failure')
if os.environ.get('INJECT_HANG') == os.environ.get('FAKE_ROLE'):
    import time
    while True:  # alive but never binds the port, like an unfinished import
        time.sleep(1)
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        body = json.dumps({'models':['Point'], 'address':'http://127.0.0.1:' + os.environ['EVAL_POINT_WORKER_PORT']}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args): pass
HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
'''


def create_fixture_workers(project):
    workers = project / "AdaReasoner/tool_server/tool_workers/online_workers"
    workers.mkdir(parents=True)
    # A namespace-only fixture loses to a regular package later on sys.path.
    # The real AdaReasoner package may be importable: make every fixture package
    # explicit so these tests can never start production model services.
    for package in (workers, workers.parent, workers.parent.parent):
        (package / "__init__.py").write_text("")
    for role, name in [("controller", "controller.py"), ("point", "molmo_point_worker.py")]:
        (workers / name).write_text(f"import os\nos.environ['FAKE_ROLE'] = '{role}'\n" + FAKE_SERVICE)
    return workers


def run_fixture_batch(command, project, env, timeout=45):
    # subprocess.run(timeout=...) kills only the shell. Its service children
    # otherwise survive and keep the captured pipes open or occupy ports.
    process = subprocess.Popen(command, cwd=project, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        if process.poll() is None and os.getpgid(process.pid) == process.pid:
            os.killpg(process.pid, signal.SIGKILL)  # Only this fixture session.
        stdout, stderr = process.communicate(timeout=10)
        evidence = []
        for path in sorted((project / "output").rglob("*")):
            if path.is_file() and path.suffix in {".log", ".json", ".jsonl"}:
                evidence.append(f"{path.relative_to(project)}:\n"
                                + path.read_text(errors="replace")[-16000:])
        raise AssertionError(
            f"Fixture timed out after {timeout}s; owned process group cleaned up.\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}\n" + "\n".join(evidence)
        ) from exc
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


class FixtureIsolationTest(unittest.TestCase):
    def test_timeout_preserves_output_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(AssertionError, "fixture-started"):
                run_fixture_batch([sys.executable, "-u", "-c",
                                   "import time; print('fixture-started'); time.sleep(30)"],
                                  Path(directory), os.environ.copy(), timeout=0.5)

    def test_fixture_wins_even_when_real_package_is_on_pythonpath(self):
        # An evaluation inherits a PYTHONPATH with the real package. Resolving a
        # spec does not execute either controller/worker or request a GPU.
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            workers = create_fixture_workers(project)
            environment = {**os.environ, "PYTHONPATH": os.pathsep.join([
                str(project / "AdaReasoner"), str(ROOT / "AdaReasoner")])}
            probe = (
                "import importlib.util,json\n"
                "print(json.dumps([importlib.util.find_spec('tool_server.tool_workers."
                "online_workers.' + name).origin for name in "
                "('controller','molmo_point_worker')]))\n"
            )
            result = subprocess.run([sys.executable, "-c", probe], cwd=project,
                                    env=environment, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), [str(workers / name) for name in
                             ("controller.py", "molmo_point_worker.py")])


if __name__ == "__main__":
    unittest.main()
