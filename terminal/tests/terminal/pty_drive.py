#!/usr/bin/env python3
"""Run a command in a real terminal and answer its questions: a pty on Linux and macOS, a pseudo-console (ConPTY, Windows 10
1809 and later) on Windows.  For the real-package flow tests (update_model_flow.sh) and for prompts that ask only in a console.

    pty_drive.py [--timeout S] [--cols N --rows N] [--quit-after S --quit-with KEYS] [--answer 'REGEX=>TEXT' ...] -- command args

Each --answer is used once, in order, the first time its REGEX shows in what the command printed after the previous answer; TEXT is typed followed by
Enter (TEXT may be empty; the TEXT ^C is Ctrl+C, without Enter).  The whole transcript goes to stdout (control codes kept: the screens are drawn with them); the exit code is the command's,
or 124 when the time ran out.  Standard library only.
"""
import argparse
import os
import re
import subprocess
import sys
import time


class PosixTerminal:
    ENTER = "\n"

    def __init__(self, cmd, cols, rows):
        import fcntl
        import pty
        import struct
        import termios
        self.code = None
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.environ["TERM"] = os.environ.get("TERM", "xterm-256color")
            os.execvp(cmd[0], cmd)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def read(self, wait):
        """What was printed: b"" for nothing within `wait` seconds, None at the end."""
        import select
        if not select.select([self.fd], [], [], wait)[0]:
            return b""
        try:
            return os.read(self.fd, 65536) or None
        except OSError:
            return None

    def write(self, data):
        os.write(self.fd, data)

    def kill(self):
        os.kill(self.pid, 15)

    def wait(self):
        try:
            return os.waitstatus_to_exitcode(os.waitpid(self.pid, 0)[1])
        except ChildProcessError:
            return 0


class WindowsTerminal:
    """The same through CreatePseudoConsole.  To the command it is a console like any other: GetConsoleMode, msvcrt.kbhit and
    Ctrl+C all work, which a pipe on stdin cannot give.  No window opens and the keyboard focus stays where it is."""
    ENTER = "\r"

    def __init__(self, cmd, cols, rows):
        import ctypes
        import queue
        import threading
        from ctypes import wintypes as w
        self.ct, self.k = ctypes, ctypes.WinDLL("kernel32", use_last_error=True)
        k, P = self.k, ctypes.c_void_p

        class Startup(ctypes.Structure):                 # STARTUPINFOEXW
            _fields_ = [("cb", w.DWORD), ("reserved", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR),
                        ("x", w.DWORD), ("y", w.DWORD), ("xsize", w.DWORD), ("ysize", w.DWORD), ("xchars", w.DWORD),
                        ("ychars", w.DWORD), ("fill", w.DWORD), ("flags", w.DWORD), ("show", w.WORD), ("cb2", w.WORD),
                        ("reserved2", P), ("stdin", P), ("stdout", P), ("stderr", P), ("attributes", P)]

        class Process(ctypes.Structure):                 # PROCESS_INFORMATION
            _fields_ = [("process", P), ("thread", P), ("pid", w.DWORD), ("tid", w.DWORD)]

        k.CreatePseudoConsole.argtypes = [w._COORD, P, P, w.DWORD, P]
        k.CreatePseudoConsole.restype = ctypes.c_long
        k.ClosePseudoConsole.argtypes = [P]
        k.ClosePseudoConsole.restype = None
        k.CreatePipe.argtypes = [P, P, P, w.DWORD]
        k.InitializeProcThreadAttributeList.argtypes = [P, w.DWORD, w.DWORD, P]
        k.UpdateProcThreadAttribute.argtypes = [P, w.DWORD, ctypes.c_size_t, P, ctypes.c_size_t, P, P]
        k.CreateProcessW.argtypes = [w.LPCWSTR, w.LPWSTR, P, P, w.BOOL, w.DWORD, P, w.LPCWSTR, P, P]
        k.ReadFile.argtypes = k.WriteFile.argtypes = [P, P, w.DWORD, P, P]
        k.WaitForSingleObject.argtypes = [P, w.DWORD]
        k.GetExitCodeProcess.argtypes = [P, P]
        k.TerminateProcess.argtypes = [P, w.UINT]
        k.CloseHandle.argtypes = [P]

        def ok(value):
            if not value:
                raise ctypes.WinError(ctypes.get_last_error())

        keys_read, self.keys, self.screen, screen_write, self.console = P(), P(), P(), P(), P()
        ok(k.CreatePipe(ctypes.byref(keys_read), ctypes.byref(self.keys), None, 0))
        ok(k.CreatePipe(ctypes.byref(self.screen), ctypes.byref(screen_write), None, 0))
        hr = k.CreatePseudoConsole(w._COORD(cols, rows), keys_read, screen_write, 0, ctypes.byref(self.console))
        if hr:
            raise OSError(f"CreatePseudoConsole failed: 0x{hr & 0xffffffff:08x}")
        k.CloseHandle(keys_read)
        k.CloseHandle(screen_write)
        size = ctypes.c_size_t()
        k.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        attributes = ctypes.create_string_buffer(size.value)
        ok(k.InitializeProcThreadAttributeList(attributes, 1, 0, ctypes.byref(size)))
        ok(k.UpdateProcThreadAttribute(attributes, 0, 0x00020016, self.console, ctypes.sizeof(P), None, None))
        # STARTF_USESTDHANDLES with empty handles: without it a command started from a program whose own output is redirected
        # (a test runner, CI) gets those pipes instead of the new console
        start = Startup(cb=ctypes.sizeof(Startup), flags=0x100, attributes=ctypes.addressof(attributes))
        self.info = Process()
        # "ignore Ctrl+C" is inherited, and a runner that starts its commands in a process group of their own has it on: without
        # this the typed ^C does nothing to the command
        k.SetConsoleCtrlHandler(None, False)
        ok(k.CreateProcessW(None, ctypes.create_unicode_buffer(subprocess.list2cmdline(cmd)), None, None, False,
                            0x00080000, None, None, ctypes.byref(start), ctypes.byref(self.info)))
        self.output, self.closed = queue.Queue(), False
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        buf, n = self.ct.create_string_buffer(65536), self.ct.c_ulong()
        while self.k.ReadFile(self.screen, buf, len(buf), self.ct.byref(n), None) and n.value:
            self.output.put(buf.raw[:n.value])
        self.output.put(None)

    def read(self, wait):
        import queue
        try:
            return self.output.get(timeout=wait)
        except queue.Empty:
            # the pipe ends only when the pseudo-console is closed, and that is ours to do once the command is gone
            if not self.closed and self.k.WaitForSingleObject(self.info.process, 0) == 0:
                self.closed = True
                self.k.ClosePseudoConsole(self.console)
            return b""

    def write(self, data):
        self.k.WriteFile(self.keys, data, len(data), self.ct.byref(self.ct.c_ulong()), None)

    def kill(self):
        self.k.TerminateProcess(self.info.process, 124)
        if not self.closed:
            self.closed = True
            self.k.ClosePseudoConsole(self.console)      # also ends what the command started in this console

    def wait(self):
        code = self.ct.c_ulong()
        self.k.WaitForSingleObject(self.info.process, 30000)
        self.k.GetExitCodeProcess(self.info.process, self.ct.byref(code))
        return code.value


def plain_text(s: str) -> str:
    """Without control codes.  Windows sends a run of spaces as "cursor right" and a new line as "cursor to"."""
    s = re.sub(r"\x1b\[(\d*)C", lambda m: " " * int(m[1] or 1), s)
    s = re.sub(r"\x1b\[[0-9;]*H", "\n", s)
    s = re.sub(r"\x1b\][^\x07\x1b]*(\x07|\x1b\\)", "", s)      # the window title
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--cols", type=int, default=140)
    ap.add_argument("--rows", type=int, default=45)
    ap.add_argument("--answer", action="append", default=[])
    ap.add_argument("--quit-after", type=float, default=0, help="seconds after which --quit-with is typed (a screen that never ends by itself)")
    ap.add_argument("--quit-with", default="q")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    answers = []
    for item in a.answer:
        pattern, _, text = item.partition("=>")
        answers.append((re.compile(pattern), text))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    term = (WindowsTerminal if os.name == "nt" else PosixTerminal)(cmd, a.cols, a.rows)
    start = time.monotonic()
    seen = ""                      # what was printed since the last answer
    quit_sent = False
    code = None
    while True:
        if time.monotonic() - start > a.timeout:
            term.kill()
            code = 124
            break
        if a.quit_after and not quit_sent and time.monotonic() - start > a.quit_after:
            term.write(a.quit_with.encode())
            quit_sent = True
        data = term.read(0.2)
        if data is None:
            break
        if data:
            text = data.decode("utf-8", "replace")
            sys.stdout.write(text)
            sys.stdout.flush()
            seen += text
            if answers and answers[0][0].search(plain_text(seen)):
                typed = answers.pop(0)[1]
                term.write(b"\x03" if typed == "^C" else (typed + term.ENTER).encode())
                seen = ""
    ended = term.wait()
    code = ended if code is None else code
    sys.stdout.write(f"\n[pty_drive] exit {code}; unanswered: {[p.pattern for p, _ in answers]}\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
