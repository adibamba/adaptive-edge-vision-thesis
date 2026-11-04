#!/usr/bin/env python3
"""Scan a folder for things that should not go into a public repo.

Usage:  python scripts/check_public_release.py [folder]     (default: current folder)
Exit code 0 = nothing found, 1 = findings to review.

Checks text files for: IPv4 addresses, Windows/Unix user paths, e-mail addresses,
private keys, API keys/tokens/passwords; and flags key files, model weights,
datasets and files over 20 MB. It is a helper, not a guarantee: read what it reports.
"""
import os, re, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".idea", ".vscode"}
TEXT_EXT = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".cfg", ".ini", ".toml",
            ".csv", ".sh", ".ps1", ".bat", ".ipynb", ".js", ".html", ".env", ""}
BAD_NAMES = re.compile(r"(\.pem|\.key|\.pfx|\.p12|id_rsa|id_ed25519|\.env|credentials|secret)", re.I)
HEAVY_EXT = {".pt", ".pth", ".onnx", ".ckpt", ".h5", ".zip", ".tar", ".gz", ".docx", ".pdf"}
MAX_MB = 20

PATTERNS = {
    "IPv4 address":     re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    "Windows user path": re.compile(r"[A-Za-z]:\\\\?Users\\\\?[^\\\s\"']+", re.I),
    "Unix home path":   re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/"),
    "E-mail address":   re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "Private key":      re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "Key/token/password": re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd|pwd)\b\s*[:=]\s*['\"]?[^\s'\",]{6,}"),
    "GitHub/Azure token": re.compile(r"\b(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AccountKey=[A-Za-z0-9+/=]{20,})"),
}
# harmless values that look like IPs
IP_OK = {"0.0.0.0", "127.0.0.1", "255.255.255.255", "1.0.0.0"}

findings = []
def add(kind, path, line_no, text):
    findings.append((kind, path, line_no, text.strip()[:120]))

for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    for fn in filenames:
        p = os.path.join(dirpath, fn)
        rel = os.path.relpath(p, ROOT)
        ext = os.path.splitext(fn)[1].lower()
        try:
            size_mb = os.path.getsize(p) / 1e6
        except OSError:
            continue
        if BAD_NAMES.search(fn):
            add("Sensitive file name", rel, 0, fn)
        if ext in HEAVY_EXT:
            add("Weights/archive/document (check licence/need)", rel, 0, f"{size_mb:.1f} MB")
        if size_mb > MAX_MB:
            add(f"File over {MAX_MB} MB", rel, 0, f"{size_mb:.1f} MB")
        if ext not in TEXT_EXT or size_mb > 50:
            continue
        try:
            with open(p, encoding="utf-8", errors="ignore") as f:
                for i, line in enumerate(f, 1):
                    for kind, rx in PATTERNS.items():
                        for m in rx.finditer(line):
                            val = m.group(0)
                            if kind == "IPv4 address" and (val in IP_OK or re.fullmatch(r"\d+\.\d+\.\d+\.\d+", val) and val.split(".")[0] == "0"):
                                continue
                            if kind == "IPv4 address" and re.search(r"(version|==|>=)\s*$", line[:m.start()]):
                                continue
                            add(kind, rel, i, line)
        except OSError:
            pass

if not findings:
    print("No findings. Still read the README and git log before going public.")
    sys.exit(0)
findings.sort(key=lambda x: (x[0], x[1], x[2]))
cur = None
for kind, rel, ln, txt in findings:
    if kind != cur:
        print(f"\n== {kind} ==")
        cur = kind
    print(f"  {rel}:{ln}  {txt}" if ln else f"  {rel}  ({txt})")
print(f"\n{len(findings)} finding(s). Fix or confirm each before making the repo public.")
sys.exit(1)
