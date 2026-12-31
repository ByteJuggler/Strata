"""The RAM check at start (`--ram-check off|warn|ask`, or "ram_check" in strata-<model>.json): say, before the engine
loads and again once it has, when the PC has too little free RAM for the model's experts.

Why: when the engine cannot get the RAM for its expert arena it does not fail. It reads the experts from the model files
instead, like --mmap-experts (generate.cpp, #4846 and #5327), and says so in one line of its log. The answers are the same,
but prompts and decode can be several times slower, and the start looks normal. Measured on one PC (RTX 3090 24 GB,
Ryzen 5 5600X, 64 GB RAM, engine 0.1.63, Qwen3.8-Flash-Next IQ3_XXS at 262,144 context): with a browser holding about
55 GB, 11.9 GiB was free for a 40.0 GiB arena and a 1,550-token answer came at 28 tok/s; with the browser closed and the
experts in RAM, the same config's short chats ran at a median of 92 tok/s (other prompts, 100 tokens each). Nothing in the
server window said why. Free RAM changes from day to day on a desktop PC, so a config that was fine yesterday can be slow
today without any change to it.

What it does:
- before the start (the pack says how many bytes of experts the arena needs: the "total" of native_experts.txt, or the
  size of experts.bin): free RAM below that is "short" (the engine will read from the files), below that plus 4 GiB
  "tight" (the arena may still not fit beside the K/V and buffers the engine pins too);
- after the start: the engine's own "not enough RAM for the expert arena" line, which is the final word;
- each time it names the three programs holding the most memory, since that is what a person can close;
- "warn" only prints. "ask" also asks, but only when the server runs in a console window (stdin is a terminal), and goes on by itself
  after 60 seconds so a start nobody watches never waits forever. "off" (the default: the check is opt-in) says nothing.

None of this changes what the engine does: it starts with the same arguments either way. A config with --mmap-experts,
--resident-experts, --resident-budget-gib or --shared-expert-arena chose another source for its experts and is not checked.
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

MODES = ("warn", "ask", "off")
DEFAULT_MODE = "off"             # opt-in: without the flag or the config key a start is as it was before the check
MODE = DEFAULT_MODE              # this server's mode, set once by serve.server._main ("off": the fact is not kept either)
# Beside the arena: the pinned K/V (3 GiB at 262K int8 here), staging buffers, headroom.  Between this check and the loading of
# the experts about 5.8 GiB more was taken (Qwen3.8-Flash-Next IQ3_XXS at 262K, RTX 3090, engine 0.1.97): with 4 GiB here a
# start with 45.2 GiB free for a 40.0 GiB arena got no notice and still fell back; one with 47.0 GiB free fitted.
TIGHT_MARGIN = 8 * 2**30
ASK_TIMEOUT_S = 60.0
NOT_ARENA = ("--mmap-experts", "--resident-experts", "--resident-budget-gib", "--shared-expert-arena")
_TOTAL = re.compile(r"\btotal (\d+)")
# generate.cpp: "strata generate: not enough RAM for the expert arena (it needs 39.97 GiB and 39.27 GiB is available
# (0.69 GiB short, after waiting)): this run reads the experts from the file, like --mmap-experts ..."
ENGINE_LINE = "not enough RAM for the expert arena"
_ENGINE_NUMBERS = re.compile(r"needs (?P<need>[\d.]+) GiB and (?P<avail>[\d.]+) GiB is available")


def resolve_mode(cli: str | None, cfg: dict) -> str:
    """The flag wins over the config's "ram_check"; neither: off.  ValueError for a value that is not a mode."""
    v = cli if cli is not None else cfg.get("ram_check", DEFAULT_MODE)
    if v not in MODES:
        raise ValueError(f'"ram_check" must be one of {", ".join(MODES)} (it is {v!r})')
    return v


def arena_bytes(args: list) -> int | None:
    """The bytes of experts the engine's arena will need, from the --pack folder; None when unknown or not an arena start."""
    if any(a in args for a in NOT_ARENA) or "--pack" not in args:
        return None
    try:
        pack = Path(args[args.index("--pack") + 1])
    except IndexError:
        return None
    try:
        with open(pack / "native_experts.txt", encoding="utf-8", errors="replace") as f:
            m = _TOTAL.search(f.readline())
        if m:
            return int(m.group(1))
    except OSError:
        pass
    try:
        return (pack / "experts.bin").stat().st_size or None
    except OSError:
        return None


def available_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001 - psutil is optional for this check
        return None


def classify(need: int, avail: int) -> str:
    if avail < need:
        return "short"
    if avail < need + TIGHT_MARGIN:
        return "tight"
    return "ok"


def top_programs(n: int = 3, procs=None, skip_pids=()) -> list[tuple[str, int, int]]:
    """[(name, bytes, processes)] of the n programs holding the most memory, grouped by name (a browser is hundreds of
    processes).  Private bytes on Windows (what closing it gives back), resident bytes elsewhere.  This server and
    `skip_pids` (the engine, once it runs: it is not something to close) are left out."""
    if procs is None:
        try:
            import psutil
            procs = psutil.process_iter(["name", "memory_info"])
        except Exception:  # noqa: BLE001
            return []
    skip = {os.getpid(), *skip_pids}
    total: dict[str, list[int]] = {}
    for p in procs:
        try:
            info = p.info if hasattr(p, "info") else p
            if getattr(p, "pid", None) in skip:
                continue
            mi = info.get("memory_info")
            used = (getattr(mi, "private", 0) or getattr(mi, "rss", 0)) if mi is not None else 0
            name = (info.get("name") or "?").removesuffix(".exe")
        except Exception:  # noqa: BLE001 - a process that ended meanwhile
            continue
        if used:
            t = total.setdefault(name, [0, 0])
            t[0] += used
            t[1] += 1
    return sorted(((k, v[0], v[1]) for k, v in total.items()), key=lambda x: -x[1])[:n]


def programs_words(top: list[tuple[str, int, int]]) -> str:
    return ", ".join(f"{name} {used / 1e9:.1f} GB" + (f" ({n} processes)" if n > 1 else "") for name, used, n in top)


def gib(x: float) -> str:
    return f"{x / 2**30:.1f} GiB"


def before_start_message(state: str, need: int, avail: int, top) -> str | None:
    """The lines printed before the start, or None when there is room."""
    if state == "ok":
        return None
    hogs = programs_words(top)
    if state == "short":
        head = (f"[strata] WARNING: not enough free RAM for this model's experts: they need {gib(need)} and {gib(avail)} "
                f"is free ({gib(need - avail)} short). The engine will read them from the model files instead, which can "
                "make prompts and answers several times slower (the answers are the same).")
    else:
        head = (f"[strata] Note: free RAM is tight for this model's experts: they need {gib(need)} and {gib(avail)} is "
                f"free, less than {gib(TIGHT_MARGIN)} to spare. If the engine cannot fit them it reads them from the model "
                "files, which is slower; the server says so once the model is loaded.")
    tail = ("         To fix it: close programs you do not need now and start the model again."
            + (f"\n         Using the most memory: {hogs}." if hogs else ""))
    return head + "\n" + tail


def parse_engine_line(line: str) -> dict | None:
    """The engine's fallback line -> {"need_gib", "available_gib", "short_gib"} (numbers None if the wording changed)."""
    if ENGINE_LINE not in line:
        return None
    m = _ENGINE_NUMBERS.search(line)
    if not m:
        return {"need_gib": None, "available_gib": None, "short_gib": None}
    need, avail = float(m["need"]), float(m["avail"])
    return {"need_gib": need, "available_gib": avail, "short_gib": round(max(0.0, need - avail), 2)}


def scan_log(path: str | None, offset: int = 0) -> dict | None:
    """The engine's fallback line in this start's part of its log (from `offset`), for when the start narrator stopped
    reading before it got there; None when the log says nothing of it."""
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    for line in text.splitlines():
        found = parse_engine_line(line)
        if found is not None:
            return found
    return None


def after_start_message(found: dict, top) -> str:
    nums = (f" (they need {found['need_gib']:.1f} GiB, {found['available_gib']:.1f} GiB was free)"
            if found.get("need_gib") is not None else "")
    hogs = programs_words(top)
    return ("[strata] WARNING: the model is running in a SLOWER MODE: there was not enough free RAM for its experts"
            f"{nums}, so the engine reads them from the model files. Prompts and answers can be several times slower than "
            "usual; the answers are the same.\n"
            "         To fix it: close programs you do not need now and start the model again."
            + (f"\n         Using the most memory now: {hogs}." if hogs else ""))


def interactive(stdin=None) -> bool:
    """A person can answer here: stdin is a console.  On Windows isatty() is also True for the NUL device (a service, a
    scheduled task, `< NUL`, Git Bash's `< /dev/null`), which no one types into, so there the handle must be a console
    as GetConsoleMode sees it (found when the first test start, with stdin from NUL, asked and waited its 60 s)."""
    s = sys.stdin if stdin is None else stdin
    try:
        if s is None or not s.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt
        handle = msvcrt.get_osfhandle(s.fileno())
        mode = ctypes.c_uint32()
        return bool(ctypes.windll.kernel32.GetConsoleMode(ctypes.c_void_p(handle), ctypes.byref(mode)))
    except (AttributeError, OSError, ValueError):
        return False


def ask(prompt: str, choices: str, on_timeout: str, timeout: float = ASK_TIMEOUT_S, read_line=None) -> str:
    """One letter of `choices` (lower case; Enter is the first), or `on_timeout` when nothing is typed in time or the
    input ends.  `read_line(timeout) -> str | None` is for tests; the default reads the console without blocking past
    the timeout (msvcrt on Windows, select elsewhere)."""
    print(prompt, end="", flush=True)
    line = (read_line or _read_line)(timeout)
    if line is None:
        print(f"\n[strata] no answer in {timeout:.0f} s: going on", flush=True)
        return on_timeout
    c = line.strip().lower()[:1]
    return c if c and c in choices else choices[0]


def _read_line(timeout: float) -> str | None:
    end = time.monotonic() + timeout
    if os.name == "nt":
        import msvcrt
        buf = ""
        while time.monotonic() < end:
            while msvcrt.kbhit():
                ch = msvcrt.getwche()
                if ch in "\r\n":
                    print(flush=True)
                    return buf
                if ch == "\b":
                    buf = buf[:-1]
                else:
                    buf += ch
            time.sleep(0.05)
        return None
    import select
    r, _, _ = select.select([sys.stdin], [], [], max(0.0, end - time.monotonic()))
    if not r:
        return None
    line = sys.stdin.readline()
    return line if line else None
