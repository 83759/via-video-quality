"""Portable shell paths and byte comparisons for offline submission tests."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path


def bash_executable():
    if os.name == "nt":
        git = shutil.which("git")
        if git:
            candidate = Path(git).resolve().parents[1] / "bin" / "bash.exe"
            if candidate.is_file():
                return str(candidate)
        return None
    return shutil.which("bash")


def shell_path(path):
    if os.name != "nt":
        return str(path)
    return subprocess.check_output(
        [bash_executable(), "-c", 'cygpath -u "$1"', "--", str(path)], text=True
    ).strip()


def file_hashes(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }
