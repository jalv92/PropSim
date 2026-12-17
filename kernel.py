#!/usr/bin/env python3
"""The tick loop of `engine.resolve`, compiled (source: kernel/src/lib.rs).

    python3 kernel.py            # which loop runs on this machine
    python3 kernel.py --build    # compile it for this machine (needs Rust)

IT IS OPTIONAL, AND IT CHANGES NO NUMBER. Where the compiled file is missing or
does not load, `engine.resolve` runs its own Python loop and gets the same
trades, roughly a hundred times slower per tick. Deleting kernel/bin is therefore
a complete way back. `test_kernel.py` is the proof that both loops agree.
"""
from __future__ import annotations

import ctypes
import platform
import sys
from pathlib import Path

import numpy as np

VERSION = 1                     # same number as in lib.rs: the layout and codes below
ROOT = Path(getattr(sys, "_MEIPASS", None) or Path(__file__).resolve().parent)
SOURCE = ROOT / "kernel" / "src" / "lib.rs"

INT64_MAX = 2 ** 63 - 1
RAN_OUT, BAR = 0, 5
REASONS = {1: "gap", 2: "stop", 3: "target", 4: "governor"}


class Scan(ctypes.Structure):
    """One open trade, as lib.rs lays it out. Same fields, same order."""
    _fields_ = [(name, ctypes.c_double if kind == "f" else ctypes.c_int64) for name, kind in (
        ("n", "i"), ("end", "i"), ("gap_limit", "i"), ("next_open", "i"),
        ("direction", "i"), ("fill", "f"), ("be", "f"), ("be_stop", "f"), ("target_through", "i"),
        ("governed", "i"), ("day_pnl", "f"), ("day_target", "f"), ("day_loss", "f"),
        ("point_value", "f"), ("contracts", "f"),
        ("i", "i"), ("resumed", "i"), ("armed", "i"), ("moved", "i"),
        ("stop", "f"), ("target", "f"), ("lo", "f"), ("hi", "f"), ("mdd", "f"),
        ("exit_i", "i"), ("exit_px", "f"))]


def library_path() -> Path | None:
    """Where this machine's compiled loop lives, or None if there is none for it."""
    system, cpu = platform.system(), platform.machine().lower()
    name = None
    if system == "Darwin":
        name = "propsim_kernel-macos.dylib"                 # Intel and Apple silicon in one
    elif cpu in ("x86_64", "amd64"):
        name = {"Windows": "propsim_kernel-windows-x64.dll",
                "Linux": "propsim_kernel-linux-x64.so"}.get(system)
    return ROOT / "kernel" / "bin" / name if name else None


def _load():
    """(library, status line). A file that does not load means the Python loop."""
    path = library_path()
    if path is None or not path.exists():
        return None, "Python loop (no compiled kernel for this machine)"
    try:
        lib = ctypes.CDLL(str(path))
        for name in ("propsim_scan_f32", "propsim_scan_f64"):
            f = getattr(lib, name)
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(Scan)]
            f.restype = ctypes.c_int64
        lib.propsim_version.restype = ctypes.c_int64
        lib.propsim_source.restype = ctypes.c_uint64
        found = lib.propsim_version()
    except (OSError, AttributeError) as exc:
        return None, f"Python loop ({path.name} did not load: {exc})"
    if found != VERSION:
        return None, f"Python loop ({path.name} is version {found}, this PropSim needs {VERSION})"
    return lib, f"compiled loop ({path.name})"


# Not while building: Windows refuses to replace a library that is loaded.
BUILDING = __name__ == "__main__" and "--build" in sys.argv
LIB, STATUS = (None, "building") if BUILDING else _load()


def scanner(ts, px):
    """The compiled loop bound to one tape, or None when it has no code for it.

    `scan(s)` advances the `Scan` and returns RAN_OUT, BAR or a key of REASONS.
    """
    if LIB is None:
        return None
    if not all(isinstance(a, np.ndarray) and a.ndim == 1 and a.flags.c_contiguous and a.flags.aligned
               for a in (ts, px)):
        return None
    run = (LIB.propsim_scan_f32 if px.dtype == np.float32 else
           LIB.propsim_scan_f64 if px.dtype == np.float64 else None)
    if run is None or ts.dtype != np.int64 or len(ts) != len(px):
        return None

    def scan(s: Scan) -> int:
        # .ctypes.data on every call keeps both arrays alive for as long as `scan` is.
        code = run(ts.ctypes.data, px.ctypes.data, s)
        if code < 0:
            raise RuntimeError(f"the compiled loop refused its input (i={s.i}, end={s.end}, n={s.n})")
        return code
    return scan


def source_hash() -> int:
    """FNV-1a of lib.rs, the same sum the binary carries of the source it came from."""
    h = 0xCBF29CE484222325
    for byte in SOURCE.read_bytes():
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def build() -> Path:
    """Compile lib.rs into kernel/bin for this machine."""
    import shutil
    import subprocess
    out = library_path()
    if out is None:
        raise SystemExit(f"no kernel name for {platform.system()} {platform.machine()}")
    cargo = shutil.which("cargo") or shutil.which("cargo", path=str(Path.home() / ".cargo" / "bin"))
    if not cargo:
        raise SystemExit("Rust is missing. Install it from https://rustup.rs and run this again.")
    crate, target = ROOT / "kernel", ROOT / "kernel" / "target"
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".new")           # swapped in whole, never half written
    if platform.system() == "Darwin":
        cpus = ("aarch64-apple-darwin", "x86_64-apple-darwin")
        for cpu in cpus:
            subprocess.run([cargo, "build", "--release", "--locked", "--target", cpu], cwd=crate, check=True)
        subprocess.run(["lipo", "-create", "-output", str(tmp),
                        *(str(target / cpu / "release" / "libpropsim_kernel.dylib") for cpu in cpus)], check=True)
    else:
        subprocess.run([cargo, "build", "--release", "--locked"], cwd=crate, check=True)
        built = "propsim_kernel.dll" if platform.system() == "Windows" else "libpropsim_kernel.so"
        shutil.copyfile(target / "release" / built, tmp)
    try:
        tmp.replace(out)
    except PermissionError:
        raise SystemExit(f"{out.name} is in use. Close PropSim and run this again.")
    # Asked of a new process: this one must not load it, and an old copy could linger.
    subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True)
    return out


if __name__ == "__main__":
    if BUILDING:
        print("built", build())
    else:
        print(STATUS)
