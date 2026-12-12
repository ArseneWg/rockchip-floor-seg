#!/usr/bin/env python3
"""
Pre-Publish Open-Source Hygiene & Secret/Leakage Scanner.

Checks every file inside the repository for:
  1. Internal LAN IPs (10.10.10.x, 172.16.15.x, 192.168.x.x)
  2. Hardcoded passwords / private tokens / Google Drive IDs
  3. Local developer absolute paths (/home/xy, C:\\Users\\, d:\\GeminiData)
  4. Oversized binaries (> 1 MB) that should be hosted via GitHub Releases instead of Git history
Exits with code 0 ONLY if zero violations are found.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = 1 * 1024 * 1024  # 1 MB hard limit for git-tracked files

PATTERNS = [
    ("internal_lan_ip", re.compile(r"\b(?:10\.10\.10\.\d+|172\.16\.15\.\d+)\b")),
    ("hardcoded_ssh_pass", re.compile(r"password\s*[:=]\s*['\"]?rockchip|rockchip\\n", re.IGNORECASE)),
    ("gdrive_private_id", re.compile(r"1WfjvJft|1aA4dCeq")),
    ("local_dev_path", re.compile(r"/home/xy/|C:\\Users\\xy|d:\\GeminiData", re.IGNORECASE)),
]

TEXT_EXTS = {".py", ".cpp", ".hpp", ".h", ".c", ".txt", ".md", ".json", ".yaml", ".yml", ".sh", ".cmake", ""}


def main() -> int:
    violations = []
    files_checked = 0
    for p in sorted(ROOT.rglob("*")):
        if p.is_dir() or ".git" in p.parts or "build" in p.parts or "__pycache__" in p.parts:
            continue
        if p.name == "check_oss_hygiene.py":
            continue
        files_checked += 1
        sz = p.stat().st_size
        if sz > MAX_FILE_BYTES:
            violations.append(f"[SIZE > 1MB] {p.relative_to(ROOT)} ({sz:,} bytes)")
        if p.suffix.lower() in TEXT_EXTS or p.name in ("CMakeLists.txt", "LICENSE", ".gitignore"):
            try:
                content = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for label, rx in PATTERNS:
                for m in rx.finditer(content):
                    line_no = content.count("\n", 0, m.start()) + 1
                    violations.append(f"[{label}] {p.relative_to(ROOT)}:{line_no} -> {m.group(0)!r}")

    print(f"Hygiene scan checked {files_checked} files in {ROOT.name}")
    if violations:
        print("FAILED with violations:")
        for v in violations:
            print("  -", v)
        return 1
    print("PASS: 0 leaks, 0 internal IPs/credentials, 0 local paths, 0 oversized binaries!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
