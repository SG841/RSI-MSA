"""Defense in depth for small research recipes. Not a hostile-code VM."""

from __future__ import annotations

import ast
import builtins
import ctypes
import errno
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .config import ROOT, read_json, sha256_file, write_json

PROTECTED_FILES = [
    "rsi/evaluator.py",
    "rsi/metrics.py",
    "rsi/data.py",
    "rsi/diagnostics.py",
    "rsi/sandbox.py",
    "rsi/config.py",
]
ALLOWED = {"torch", "math", "numpy", "typing", "functools", "collections", "dataclasses"}
BLOCKED_MODULES = (
    "torch.hub",
    "torch.utils.data",
    "torch.distributed",
    "torch.multiprocessing",
    "torch.utils.cpp_extension",
    "torch.package",
    "torch.serialization",
    "torch.jit",
    "torch.ops",
    "numpy.ctypeslib",
    "numpy.f2py",
    "numpy.distutils",
)
BANNED_NAMES = set(
    """
open exec eval compile __import__ globals locals vars getattr setattr delattr input breakpoint
exit quit memoryview __builtins__ help dir type object builtins os sys subprocess socket ctypes
inspect pathlib importlib pickle pdb
""".split()
)
BANNED_ATTRS = BANNED_NAMES | set(
    """
load save hub system popen Popen remove unlink rmtree fromfile loadtxt genfromtxt memmap
tofile from_file manual_seed manual_seed_all seed set_rng_state read write dumps dump savetxt
savez savez_compressed fromregex ctypeslib data_ptr storage untyped_storage multiprocessing
distributed utils serialization ops package jit cuda set_default_device set_default_dtype
set_num_threads set_grad_enabled set_deterministic_debug_mode use_deterministic_algorithms
getenv environ modules format_map download_url_to_file load_library
""".split()
)
BANNED_STRINGS = (".pkl", "regression_labels", "aligned_50")


def protected_hashes(root=ROOT):
    return {name: sha256_file(Path(root) / name) for name in PROTECTED_FILES}


def _bad_attr(name):
    return name in BANNED_ATTRS or (name.startswith("__") and name not in {"__init__", "__name__"})


def _module_allowed(path):
    return (
        path.split(".")[0] in ALLOWED
        and not any(path == m or path.startswith(m + ".") for m in BLOCKED_MODULES)
        and not any(_bad_attr(key) or key.startswith("_") or key == "*" for key in path.split("."))
    )


def static_check(code):
    if not isinstance(code, str) or code.count("\n") > 600 or len(code) > 80000:
        return False, "Missing or oversized recipe (600 lines, 80k chars)"
    try:
        tree = ast.parse(code)
        functions = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        cfg = [
            n.value
            for n in tree.body
            if isinstance(n, (ast.Assign, ast.AnnAssign))
            and any(
                isinstance(t, ast.Name) and t.id == "CONFIG"
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
            )
        ]
        if len(cfg) != 1 or not isinstance(ast.literal_eval(cfg[0]), dict):
            return False, "Require one literal CONFIG dictionary"
        for required in ("build_model", "compute_loss"):
            if functions.count(required) != 1:
                return False, f"Require one {required} function"
        for n in ast.walk(tree):
            reason = None
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                prefix = ""
                if isinstance(n, ast.ImportFrom):
                    if n.level or not n.module:
                        return False, "Relative import"
                    prefix = n.module + "."
                for alias in n.names:
                    if not _module_allowed(prefix + alias.name) or _bad_attr(alias.asname or ""):
                        reason = f"Forbidden import {prefix}{alias.name}"
            elif isinstance(n, ast.Name) and (n.id in BANNED_NAMES or n.id.startswith("__")):
                reason = f"Forbidden name {n.id}"
            elif isinstance(n, ast.Attribute):
                if _bad_attr(n.attr):
                    reason = f"Forbidden attribute {n.attr}"
                elif isinstance(n.ctx, (ast.Store, ast.Del)) and not (
                    isinstance(n.value, ast.Name) and n.value.id == "self"
                ):
                    reason = "Only attributes of self may be assigned"
            elif (
                isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and n.name.startswith("__")
                and n.name != "__init__"
            ):
                reason = "Forbidden special method"
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                reason = "Shared mutable state is forbidden"
            elif isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes)):
                if any(b in str(n.value).lower() for b in BANNED_STRINGS):
                    reason = "Forbidden data reference"
            if reason:
                return False, f"Line {n.lineno}: {reason}"
        compile(tree, "<recipe>", "exec")
    except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, "ok"


def load_recipe(code):
    """Only called inside the evaluator, on exactly the bytes checked here."""
    ok, reason = static_check(code)
    if not ok:
        raise ValueError(reason)

    def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
        if (
            level
            or not _module_allowed(name)
            or any(not _module_allowed(name + "." + key) for key in fromlist or ())
        ):
            raise ImportError(name)
        return builtins.__import__(name, globals, locals, fromlist, level)

    safe = {
        k: v for k, v in vars(builtins).items() if k not in BANNED_NAMES and not k.startswith("_")
    }
    safe.update(__import__=restricted_import, __build_class__=builtins.__build_class__)
    scope = {"__name__": "candidate", "__builtins__": safe}
    exec(compile(code, "<recipe>", "exec"), scope)
    return SimpleNamespace(
        **{
            k: scope[k]
            for k in ("CONFIG", "build_model", "compute_loss", "build_optimizer", "build_scheduler")
            if k in scope
        }
    )


def restrict_cpu_worker(required=False):
    """On Linux, allow reads of Python libraries only and block outbound operations.

    Run after data (and the output fd) are opened and before loading the candidate.
    This restriction applies for the remaining life of this disposable worker.
    """
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"}:
        if required:
            raise RuntimeError("Worker isolation requires Linux with Landlock and libseccomp")
        return "process-only"
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)  # landlock_create_ruleset(VERSION)
    if abi < 1:
        if required:
            raise RuntimeError("Landlock unavailable")
        return "process-only"
    try:
        sec = ctypes.CDLL("libseccomp.so.2")
    except OSError:
        if required:
            raise
        return "process-only"
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with open("/proc/self/statm") as stat:
        used = int(stat.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = min([used + 8 * 1024**3] + [n for n in (soft, hard) if n > 0])
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int)]

    def checked(rc):
        if rc < 0:
            raise OSError(ctypes.get_errno(), "Worker isolation setup failed")
        return rc

    paths = {sysconfig.get_path(k) for k in ("stdlib", "platstdlib", "purelib", "platlib")}
    paths.update(("/usr/lib", "/lib", "/usr/share/zoneinfo", "/dev/urandom", "/dev/null"))
    # ABI 1 handles bits 0..12. ABI 2 adds REFER, ABI 3 adds TRUNCATE.
    access = ctypes.c_uint64((1 << (12 + min(3, abi))) - 1)
    ruleset = checked(libc.syscall(444, ctypes.byref(access), 8, 0))
    try:
        for path in sorted(paths):
            if not os.path.exists(path):
                continue
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(12 if os.path.isdir(path) else 4, fd)  # READ_FILE, READ_DIR
                checked(libc.syscall(445, ruleset, 1, ctypes.byref(rule), 0))
            finally:
                os.close(fd)
        checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall(446, ruleset, 0))
    finally:
        os.close(ruleset)
    sec.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(sec.seccomp_init(0x7FFF0000))
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    try:
        for name in (
            "socket",
            "connect",
            "bind",
            "execve",
            "execveat",
            "ptrace",
            "process_vm_writev",
            "process_vm_readv",
            "fork",
            "vfork",
            "kill",
            "truncate",
            "mount",
            "unshare",
            "io_uring_setup",
        ):
            number = sec.seccomp_syscall_resolve_name(name.encode())
            if number >= 0:
                checked(sec.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, number, 0))
        checked(sec.seccomp_load(ctx))
    finally:
        sec.seccomp_release(ctx)
    return f"landlock-v{abi}+seccomp"


def run_evaluator(recipe, config, out, *, seeds=None, timeout=1800, final_test=False, run=None):
    """Always spawn a fresh interpreter. Never reuse stale results on a crash."""
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable,
        "-B",
        "-m",
        "rsi.evaluator",
        "--recipe",
        str(Path(recipe).resolve()),
        "--config",
        str(Path(config).resolve()),
    ]
    if seeds is not None:
        args += ["--seeds", *map(str, seeds)]
    if final_test:
        if run is None:
            raise ValueError("A completed run is required for final testing")
        args += ["--final-test", "--run", str(Path(run).resolve())]
    env = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "LANG", "SYSTEMROOT")
        if k in os.environ
    }
    env.update(
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        target = Path(scratch) / "eval.json"
        env.update(HOME=scratch, TMPDIR=scratch)
        try:
            with tempfile.TemporaryFile() as err:
                p = subprocess.run(
                    [*args, "--out", str(target)],
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=err,
                    timeout=timeout,
                )
                err.seek(max(0, err.tell() - 3000))
                detail = err.read().decode(errors="replace")
            if p.returncode or not target.is_file() or target.stat().st_size > 32 * 1024**2:
                raise RuntimeError(f"Exit {p.returncode}: {detail}")
            ev = read_json(target)
            if not isinstance(ev, dict) or ev.get("status") not in ("ok", "error"):
                raise ValueError("Malformed evaluator output")
        except subprocess.TimeoutExpired:
            ev = {
                "status": "error",
                "error_type": "Timeout",
                "error": f"Exceeded {timeout}s",
                "eval_time": timeout,
            }
        except (OSError, RuntimeError, ValueError) as exc:
            ev = {"status": "error", "error_type": "Crash", "error": str(exc)[-3000:]}
    write_json(out, ev)
    return ev
