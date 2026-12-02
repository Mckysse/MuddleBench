#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import ipaddress
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".venv", "venv", "third_party"}
BINARY_SCAN_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
SKIP_TEXT_SUFFIXES = BINARY_SCAN_SUFFIXES | {".pyc", ".pyo", ".zip", ".tar", ".gz"}
FORBIDDEN_TREE_NAMES = {"models.yaml", ".env"}
FORBIDDEN_TREE_DIRS = {"outputs", "runs", "data", ".llm_cache", "logs", "backup"}
CJK_EXEMPT_FILES = {"configs/lhaw_questions.json"}

SECRET_VAR_RE = re.compile(r"(?:api.?key|app.?key|app.?id|secret|access.?token|password)$", re.I)
PLACEHOLDER_RE = re.compile(r"(?:YOUR_|SAMPLE_|EXAMPLE|PLACEHOLDER|EMPTY|Bearer\s*\{)", re.I)
URL_RE = re.compile(r"https?://[^\s\x22\x27<>`]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _build_forbidden_regex() -> re.Pattern[str]:
    parts = [
        r"chaos" + r"bench",
        r"chaos_" + r"bench",
        r"woa\." + r"com",
        r"oa\." + r"com",
        r"taiji" + r"fs",
        r"api\." + r"taiji",
        r"apdceph" + r"fs",
        r"share_" + r"303740000",
        r"(?-i:/Users/[A-Za-z0-9_.-]+|/home/(?!user\b)[A-Za-z0-9_.-]+)",
        r"bd" + r"chen",
        r"hun" + r"yuan",
        r"\bhy" + r"3\b",
        r"\bhy" + r"4\b",
        r"tencent" + r"64",
        r"\bvenus\b",
        r"\bjizhi\b",
        r"model_" + r"marker",
        r"llm_" + r"auth",
        r"llm_" + r"url",
        r"\b28\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
        r"dsv4" + r"flash",
        r"glm53" + r"-flash",
        r"qwen38" + r"-27b",
        r"gpt-5-6" + r"-sol",
        r"claude-opus" + r"-4-8",
        r"b4_quad" + r"_key",
        r"gen_prefix" + r"\.py",
        r"\bCHG-\d{2,4}\b",
        r"\bP2-CHG-\d{2,4}\b",
        r"source jobs:",
        r"\b(?:hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b",
        r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----",
    ]
    return re.compile("|".join(parts), re.IGNORECASE)


def _scan_urls(rel: str, lineno: int, line: str, findings: list[str]) -> None:
    for m in URL_RE.finditer(line):
        raw_url = m.group(0).rstrip(".,);]")
        try:
            parsed = urlsplit(raw_url)
            host = parsed.hostname or ""
            if parsed.username or parsed.password:
                findings.append(f"{rel}:{lineno}: credential-bearing URL -> {raw_url[:80]}")
            try:
                addr = ipaddress.ip_address(host)
                if addr.is_private and not addr.is_loopback:
                    findings.append(f"{rel}:{lineno}: private IP host -> {host}")
            except ValueError:
                if host.endswith((".internal", ".corp", ".local")):
                    findings.append(f"{rel}:{lineno}: internal hostname -> {host}")
        except ValueError:
            continue


def _scan_python_ast(rel: str, text: str, findings: list[str]) -> None:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        findings.append(f"{rel}:{exc.lineno or 1}: invalid Python syntax ({exc.msg})")
        return
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(SECRET_VAR_RE.search(ast.unparse(t)) for t in targets):
            continue
        val = node.value
        if isinstance(val, ast.Constant) and isinstance(val.value, str) and val.value.strip():
            if not PLACEHOLDER_RE.search(val.value):
                findings.append(f"{rel}:{node.lineno}: hardcoded credential-like constant")


def _scan_binary(rel: str, fpath: Path, pattern: re.Pattern[str], findings: list[str]) -> None:
    raw = fpath.read_bytes()
    decoded = raw.decode("latin-1")
    m = pattern.search(decoded)
    if m:
        findings.append(f"{rel}:0: binary matched {m.group(0)!r}")
    if fpath.suffix.lower() == ".pdf":
        try:
            import pymupdf

            doc = pymupdf.open(fpath)
            meta = doc.metadata or {}
            for k in ("author", "title", "subject", "keywords"):
                if (meta.get(k) or "").strip():
                    findings.append(f"{rel}:0: non-empty PDF metadata {k}={meta[k]!r}")
            doc.close()
        except ImportError:
            pass


def scan_directory(root: Path, *, check_cjk: bool = True) -> tuple[int, list[str]]:
    self_path = Path(__file__).resolve()
    pattern = _build_forbidden_regex()
    findings: list[str] = []
    files_scanned = 0

    for dirpath_str, dirnames, filenames in os.walk(root):
        dirpath = Path(dirpath_str)
        for d in list(dirnames):
            if d in FORBIDDEN_TREE_DIRS:
                rel_d = (dirpath / d).resolve().relative_to(root.resolve())
                findings.append(f"{rel_d}:0: private or generated directory present in release tree")
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and d not in FORBIDDEN_TREE_DIRS]

        for fname in sorted(filenames):
            fpath = (dirpath / fname).resolve()
            if fpath == self_path:
                continue
            rel = str(fpath.relative_to(root.resolve()))
            files_scanned += 1

            if fname in FORBIDDEN_TREE_NAMES or fpath.suffix.lower() in {".pem", ".key", ".pt", ".safetensors"}:
                findings.append(f"{rel}:0: private or credential file present in release tree")
                continue

            if fpath.suffix.lower() in BINARY_SCAN_SUFFIXES:
                _scan_binary(rel, fpath, pattern, findings)
                continue

            if fpath.suffix.lower() in SKIP_TEXT_SUFFIXES:
                continue

            try:
                text = fpath.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            for lineno, line in enumerate(text.splitlines(), 1):
                m = pattern.search(line)
                if m:
                    findings.append(f"{rel}:{lineno}: matched {m.group(0)!r} -> {line.strip()[:100]}")
                _scan_urls(rel, lineno, line, findings)
                if check_cjk and rel not in CJK_EXEMPT_FILES and not rel.endswith(("items_public.jsonl", "oracle_private.jsonl")):
                    if CJK_RE.search(line):
                        findings.append(f"{rel}:{lineno}: unexpected CJK text -> {line.strip()[:80]}")
                if len(findings) >= 100:
                    return files_scanned, findings

            if fpath.suffix == ".py":
                _scan_python_ast(rel, text, findings)

    return files_scanned, findings


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify repository contains zero confidential or internal strings.")
    ap.add_argument("target", nargs="?", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--allow-cjk", action="store_true", help="Allow CJK characters in upstream dataset payloads")
    args = ap.parse_args()

    target = Path(args.target).resolve()
    count, findings = scan_directory(target, check_cjk=not args.allow_cjk)
    if findings:
        print(f"[FAIL] Scanned {count} files; found {len(findings)} issue(s):", file=sys.stderr)
        for f in findings:
            print(f"  {f}", file=sys.stderr)
        return 1
    print(f"[PASS] Scanned {count} files under {target}; 0 security/hygiene issues found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
