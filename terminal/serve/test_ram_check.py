"""The RAM check at start (serve/server_parts/ram_check.py, serve.server.start_checking_ram): no GPU, no engine."""
import io
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import server  # noqa: E402
from serve.server_parts import ram_check as rc  # noqa: E402

GiB = 2**30
# the engine's line as 0.1.63 wrote it on the PC the check was made for (Qwen3.8-Flash-Next IQ3_XXS, 64 GB RAM)
LINE = ("strata generate: not enough RAM for the expert arena (it needs 39.97 GiB and 39.27 GiB is available (0.69 GiB "
        "short, after waiting)): this run reads the experts from the file, like --mmap-experts (slower; the answers are "
        "the same). To get the arena back, free that RAM and start again")


class Mode(unittest.TestCase):
    def test_default_config_and_flag(self):
        self.assertEqual(rc.resolve_mode(None, {}), "off")        # opt-in
        self.assertEqual(rc.MODE, "off")
        self.assertEqual(rc.resolve_mode(None, {"ram_check": "ask"}), "ask")
        self.assertEqual(rc.resolve_mode("off", {"ram_check": "ask"}), "off")   # the flag wins

    def test_a_wrong_value_is_named(self):
        with self.assertRaisesRegex(ValueError, "ram_check"):
            rc.resolve_mode(None, {"ram_check": "loud"})


class ArenaBytes(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.pack = Path(self.d.name)

    def tearDown(self):
        self.d.cleanup()

    def test_native_experts_total(self):
        (self.pack / "native_experts.txt").write_text(
            "# strata native experts v3: layer gu_type ... (n_expert 512, total 42912972800; absolute offsets in x.gguf)\n0 17 20 0\n")
        self.assertEqual(rc.arena_bytes(["--pack", str(self.pack)]), 42912972800)

    def test_experts_bin_size(self):
        (self.pack / "experts.bin").write_bytes(b"\0" * 1234)
        self.assertEqual(rc.arena_bytes(["--native", "m.gguf", "--pack", str(self.pack)]), 1234)

    def test_another_expert_source_is_not_checked(self):
        (self.pack / "experts.bin").write_bytes(b"\0" * 10)
        for flag in rc.NOT_ARENA:
            self.assertIsNone(rc.arena_bytes(["--pack", str(self.pack), flag]), flag)

    def test_unknown(self):
        self.assertIsNone(rc.arena_bytes(["--pack", str(self.pack)]))
        self.assertIsNone(rc.arena_bytes([]))
        self.assertIsNone(rc.arena_bytes(["--pack"]))


class Classify(unittest.TestCase):
    def test_levels(self):
        need = 40 * GiB
        self.assertEqual(rc.classify(need, 39 * GiB), "short")
        self.assertEqual(rc.classify(need, 42 * GiB), "tight")
        self.assertEqual(rc.classify(need, int(45.2 * GiB)), "tight")    # measured: this start fell back
        self.assertEqual(rc.classify(need, 48 * GiB), "ok")

    def test_messages(self):
        top = [("chrome", 55_000_000_000, 316), ("vmmemWSL", 8_000_000_000, 1)]
        self.assertIsNone(rc.before_start_message("ok", 40 * GiB, 50 * GiB, top))
        short = rc.before_start_message("short", 40 * GiB, 12 * GiB, top)
        self.assertIn("28.0 GiB short", short)
        self.assertIn("chrome 55.0 GB (316 processes), vmmemWSL 8.0 GB", short)
        self.assertIn("close programs", short)
        self.assertIn("tight", rc.before_start_message("tight", 40 * GiB, 42 * GiB, []))


class TopPrograms(unittest.TestCase):
    def test_grouped_by_name_largest_first(self):
        mi = lambda b: types.SimpleNamespace(private=b, rss=0)  # noqa: E731
        procs = [types.SimpleNamespace(pid=1, info={"name": "chrome.exe", "memory_info": mi(3)}),
                 types.SimpleNamespace(pid=2, info={"name": "chrome.exe", "memory_info": mi(4)}),
                 types.SimpleNamespace(pid=3, info={"name": "Discord.exe", "memory_info": mi(5)}),
                 types.SimpleNamespace(pid=4, info={"name": "idle", "memory_info": None}),
                 types.SimpleNamespace(pid=os.getpid(), info={"name": "python.exe", "memory_info": mi(99)})]
        self.assertEqual(rc.top_programs(2, procs), [("chrome", 7, 2), ("Discord", 5, 1)])

    def test_the_engine_is_left_out(self):
        mi = types.SimpleNamespace(private=50, rss=0)
        procs = [types.SimpleNamespace(pid=77, info={"name": "strata.exe", "memory_info": mi}),
                 types.SimpleNamespace(pid=78, info={"name": "chrome.exe", "memory_info": types.SimpleNamespace(private=5)})]
        self.assertEqual(rc.top_programs(3, procs, skip_pids=(77,)), [("chrome", 5, 1)])

    def test_rss_where_there_is_no_private_figure(self):
        procs = [types.SimpleNamespace(pid=5, info={"name": "firefox", "memory_info": types.SimpleNamespace(rss=9)})]
        self.assertEqual(rc.top_programs(3, procs), [("firefox", 9, 1)])


class EngineLine(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(rc.parse_engine_line(LINE), {"need_gib": 39.97, "available_gib": 39.27, "short_gib": 0.7})

    def test_other_lines_and_new_wording(self):
        self.assertIsNone(rc.parse_engine_line("strata generate: expert arena: cudaHostRegister PORTABLE ok"))
        self.assertEqual(rc.parse_engine_line("strata generate: not enough RAM for the expert arena (who knows)"),
                         {"need_gib": None, "available_gib": None, "short_gib": None})

    def test_scan_log_reads_from_this_start_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.log"
            p.write_text(LINE + "\n[strata] engine started: again\nother line\n", encoding="utf-8")
            start = len((LINE + "\n").encode())
            self.assertIsNotNone(rc.scan_log(str(p), 0))
            self.assertIsNone(rc.scan_log(str(p), start))
            self.assertIsNone(rc.scan_log(None))
            self.assertIsNone(rc.scan_log(str(Path(d) / "missing.log")))

    def test_after_start_message(self):
        text = rc.after_start_message(rc.parse_engine_line(LINE), [("chrome", 55_000_000_000, 316)])
        self.assertIn("SLOWER MODE", text)
        self.assertIn("they need 40.0 GiB, 39.3 GiB was free", text)
        self.assertIn("chrome 55.0 GB", text)


class Ask(unittest.TestCase):
    def run_ask(self, line, choices="ny", on_timeout="y"):
        with redirect_stdout(io.StringIO()) as out:
            got = rc.ask("? ", choices, on_timeout, timeout=60, read_line=lambda t: line)
        return got, out.getvalue()

    def test_enter_is_the_first_choice(self):
        self.assertEqual(self.run_ask("\n")[0], "n")

    def test_a_letter(self):
        self.assertEqual(self.run_ask("Y\n")[0], "y")
        self.assertEqual(self.run_ask("retry\n", "crq", "c")[0], "r")

    def test_something_else_is_the_first_choice(self):
        self.assertEqual(self.run_ask("x\n")[0], "n")

    def test_no_answer_goes_on(self):
        got, out = self.run_ask(None)
        self.assertEqual(got, "y")
        self.assertIn("no answer in 60 s", out)

    def test_interactive_only_with_a_terminal(self):
        with mock.patch.object(rc.os, "name", "posix"):
            self.assertTrue(rc.interactive(types.SimpleNamespace(isatty=lambda: True)))
        self.assertFalse(rc.interactive(types.SimpleNamespace(isatty=lambda: False)))
        self.assertFalse(rc.interactive(object()))

    def test_the_null_device_is_no_console(self):
        # Windows says isatty() for NUL; nobody types into it (the first real test start asked and waited there)
        with open(os.devnull) as f:
            self.assertFalse(rc.interactive(f))


class FakeEngine:
    def __init__(self, found=None):
        self.start_notes = {"ram_fallback": found} if found else {}
        self.log_start = 0
        self.closed = False

    def close(self):
        self.closed = True


class StartCheckingRam(unittest.TestCase):
    CFG = {"args": ["--pack", "p"], "log": None}

    def run_start(self, mode, avail, engines, answers=(), tty=True, lazy=False):
        engines = list(engines)
        started, asked = [], []

        def start(*a, **k):
            started.append(1)
            return engines.pop(0)

        def ask(prompt, choices, on_timeout, **k):
            asked.append(prompt)
            return answers[len(asked) - 1]

        with mock.patch.object(rc, "MODE", mode), \
                mock.patch.object(rc, "arena_bytes", return_value=40 * GiB), \
                mock.patch.object(rc, "available_bytes", return_value=avail), \
                mock.patch.object(rc, "top_programs", return_value=[("chrome", 55_000_000_000, 316)]), \
                mock.patch.object(rc, "interactive", return_value=tty), \
                mock.patch.object(rc, "ask", side_effect=ask), \
                mock.patch.object(server, "start_engine_or_fallback", side_effect=start), \
                redirect_stdout(io.StringIO()) as out:
            try:
                eng = server.start_checking_ram(self.CFG, "strata.exe", None, {}, lazy, None)
                err = None
            except SystemExit as e:
                eng, err = None, str(e)
        return eng, err, len(started), asked, out.getvalue()

    def test_warn_short_says_so_and_starts(self):
        e = FakeEngine()
        eng, err, n, asked, out = self.run_start("warn", 12 * GiB, [e])
        self.assertIs(eng, e)
        self.assertEqual((n, asked), (1, []))
        self.assertIn("not enough free RAM", out)
        self.assertIn("chrome", out)

    def test_enough_ram_prints_nothing(self):
        eng, err, n, asked, out = self.run_start("ask", 50 * GiB, [FakeEngine()])
        self.assertEqual((n, asked, out), (1, [], ""))

    def test_off_and_lazy_check_nothing(self):
        for mode, lazy in (("off", False), ("ask", True)):
            eng, err, n, asked, out = self.run_start(mode, 12 * GiB, [FakeEngine(rc.parse_engine_line(LINE))], lazy=lazy)
            self.assertEqual((n, asked, out), (1, [], ""), (mode, lazy))

    def test_ask_no_stops_before_the_start(self):
        eng, err, n, asked, out = self.run_start("ask", 12 * GiB, [FakeEngine()], answers=["n"])
        self.assertEqual(n, 0)
        self.assertIn("not started", err)

    def test_ask_without_a_console_only_warns(self):
        eng, err, n, asked, out = self.run_start("ask", 12 * GiB, [FakeEngine(rc.parse_engine_line(LINE))], tty=False)
        self.assertEqual((n, asked), (1, []))
        self.assertIn("SLOWER MODE", out)

    def test_tight_does_not_ask(self):
        eng, err, n, asked, out = self.run_start("ask", 42 * GiB, [FakeEngine()])
        self.assertEqual((n, asked), (1, []))
        self.assertIn("tight", out)

    def test_after_a_fallback_continue_retry_quit(self):
        found = rc.parse_engine_line(LINE)
        first, second = FakeEngine(found), FakeEngine()
        eng, err, n, asked, out = self.run_start("ask", 42 * GiB, [first, second], answers=["r"])
        self.assertIs(eng, second)
        self.assertTrue(first.closed)
        self.assertEqual(n, 2)
        self.assertIn("starting the engine again", out)
        e = FakeEngine(found)
        eng, err, n, asked, out = self.run_start("ask", 42 * GiB, [e], answers=["c"])
        self.assertIs(eng, e)
        self.assertFalse(e.closed)
        e = FakeEngine(found)
        eng, err, n, asked, out = self.run_start("ask", 42 * GiB, [e], answers=["q"])
        self.assertTrue(e.closed)
        self.assertIn("stopped", err)

    def test_the_log_is_read_when_the_narrator_missed_the_line(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "e.log"
            log.write_text(LINE + "\n", encoding="utf-8")
            e = FakeEngine()
            with mock.patch.dict(self.CFG, {"log": str(log)}):
                eng, err, n, asked, out = self.run_start("warn", 50 * GiB, [e])
            self.assertEqual(e.start_notes["ram_fallback"]["need_gib"], 39.97)
            self.assertIn("SLOWER MODE", out)


# Runs in a console of its own (AtARealConsole): only the engine, the RAM numbers and the length of the wait are made up.
CONSOLE_CHILD = r"""
import sys
import time
from unittest import mock
sys.path.insert(0, sys.argv[1])
from serve import server
from serve.server_parts import ram_check as rc
from serve.test_ram_check import FakeEngine, GiB, LINE
real_ask, fell_back = rc.ask, rc.parse_engine_line(LINE)

def case(name, engines, wait=20, free=12):
    print("CASE", name, flush=True)
    left = list(engines)
    with mock.patch.object(rc, "MODE", "ask"), mock.patch.object(rc, "arena_bytes", return_value=40 * GiB), \
            mock.patch.object(rc, "available_bytes", return_value=free * GiB), mock.patch.object(rc, "top_programs", return_value=[]), \
            mock.patch.object(rc, "ask", side_effect=lambda *a, **k: real_ask(*a, **k, timeout=wait)), \
            mock.patch.object(server, "start_engine_or_fallback", side_effect=lambda *a, **k: left.pop(0)):
        try:
            server.start_checking_ram({"args": [], "log": None}, "strata", None, {}, False, None)
            end = "ready"
        except SystemExit as e:
            end = str(e).split(":")[0]
    print("RESULT", name, "|", end, "| starts", len(engines) - len(left), "| closed", sum(e.closed for e in engines), flush=True)

print("console", rc.interactive(), flush=True)
case("enter", [FakeEngine()])
t0 = time.monotonic()
case("silent", [FakeEngine()], wait=1)
print(f"WAITED {time.monotonic() - t0:.2f}", flush=True)
case("retry", [FakeEngine(fell_back), FakeEngine()])
case("quit", [FakeEngine(fell_back)], free=42)
case("continue", [FakeEngine(fell_back)], free=42)
"""


class AtARealConsole(unittest.TestCase):
    """The questions as a person meets them: a real console (a pty; ConPTY on Windows) and typed keys, through the real
    interactive(), ask() and _read_line(), which the tests above replace."""

    def test_the_questions_are_asked_and_the_keys_are_read(self):
        root = Path(__file__).resolve().parents[1]
        drive = root / "tests" / "terminal" / "pty_drive.py"
        with tempfile.TemporaryDirectory() as d:
            child = Path(d) / "child.py"
            child.write_text(CONSOLE_CHILD, encoding="utf-8")
            r = subprocess.run([sys.executable, str(drive), "--timeout", "90",
                                "--answer", r"CASE enter[\s\S]*\[y/N\]=>",
                                "--answer", r"CASE retry[\s\S]*\[y/N\]=>y", "--answer", r"\[C/r/q\]=>r", "--answer", r"\[y/N\]=>y",
                                "--answer", r"CASE quit[\s\S]*\[C/r/q\]=>q",
                                "--answer", r"CASE continue[\s\S]*\[C/r/q\]=>",
                                "--", sys.executable, str(child), str(root)],
                               capture_output=True, encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL)
        shown = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, shown)
        self.assertIn("unanswered: []", shown)
        self.assertIn("console True", shown)
        self.assertIn("no answer in 1 s: going on", shown)
        waited = float(re.search(r"WAITED ([\d.]+)", shown)[1])
        self.assertTrue(1 <= waited < 5, waited)         # the wait is 1 s here (60 s for a person); 5 allows for a busy PC
        self.assertEqual(re.findall(r"RESULT (\w+) \| ([^|]+) \| starts (\d) \| closed (\d)", shown), [
            ("enter", "[strata] not started", "0", "0"),
            ("silent", "ready", "1", "0"),
            ("retry", "ready", "2", "1"),
            ("quit", "[strata] stopped", "1", "1"),
            ("continue", "ready", "1", "0")], shown)


class OneRound:
    """The narrator's `done` event without the clock: it reads the log once, then the start is over."""

    def __init__(self):
        self.over = iter((False, True))

    def wait(self, timeout=None):
        return next(self.over)


class NarratorAndHealth(unittest.TestCase):
    def narrate(self, mode):
        with tempfile.TemporaryDirectory() as d:
            log, found = Path(d) / "e.log", {}
            log.write_text(LINE + "\n", encoding="utf-8")
            with mock.patch.object(rc, "MODE", mode), redirect_stdout(io.StringIO()):
                server.narrate_start(str(log), 0, [], OneRound(), heartbeat=999, found=found)
        return found

    def test_the_narrator_keeps_the_fallback(self):
        self.assertEqual(self.narrate("warn")["ram_fallback"]["available_gib"], 39.27)

    def test_off_keeps_nothing(self):
        self.assertEqual(self.narrate("off"), {})

    def test_service_reports_it_only_when_there(self):
        fb = server.Service.ram_fallback
        self.assertIsNone(fb(types.SimpleNamespace(engine=FakeEngine())))
        self.assertIsNone(fb(types.SimpleNamespace(engine=object())))
        self.assertEqual(fb(types.SimpleNamespace(engine=FakeEngine({"need_gib": 1.0})))["need_gib"], 1.0)


class BenchReport(unittest.TestCase):
    def test_the_report_says_not_comparable(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        import strata_bench as B
        text = "\n".join(B.ram_fallback_lines({"ram_fallback": {"need_gib": 39.97, "available_gib": 11.86, "short_gib": 28.11}}))
        self.assertIn("Not comparable with full-RAM runs", text)
        self.assertIn("40.0 GiB, 11.9 GiB was free", text)
        self.assertIn("not enough free RAM.", "\n".join(B.ram_fallback_lines({"ram_fallback": {"need_gib": None}})))
        self.assertEqual(B.ram_fallback_lines({}), [])
        self.assertEqual(B.ram_fallback_lines({"ram_fallback": None}), [])


if __name__ == "__main__":
    unittest.main()
