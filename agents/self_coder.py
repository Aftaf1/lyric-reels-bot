"""Self-Coding Agent with strict allowlist, compile/TypeScript validation, and rollback.

When the Vision Critic scores a render < 10.0 (or fails Blind Parity) and sets `needs_code_edit=True`,
this agent reads the targeted source files, asks Gemini for safe minimal
search/replace patches, writes them to disk, validates with `python -m py_compile`
and `tsc --noEmit`, and rolls back automatically on any error or score regression.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from agents.utils import gemini_generate_json

ALLOWED_EDIT_FILES = {
    "agents/lyric_sync.py",
    "agents/renderer.py",
    "agents/creative_director.py",
    "agents/hook_specialist.py",
    "agents/metaphor_analyst.py",
    "remotion/src/LyricReel.tsx",
    "remotion/src/Root.tsx",
    "remotion/src/types.ts",
}

MAX_PATCHES_PER_ROUND = 6
MAX_TARGET_FILES = 3


def snapshot_files(repo_root: Path, rel_paths: list[str]) -> dict[str, str]:
    snap: dict[str, str] = {}
    for rel in rel_paths:
        full = repo_root / rel
        if full.exists() and full.is_file():
            snap[rel] = full.read_text(encoding="utf-8")
    return snap


def rollback(repo_root: Path, snapshot: dict[str, str]) -> list[str]:
    restored: list[str] = []
    for rel, content in snapshot.items():
        full = repo_root / rel
        full.write_text(content, encoding="utf-8", newline="\n")
        restored.append(rel)
    if restored:
        print(f"[self_coder] Rolled back {len(restored)} file(s): {restored}")
    return restored


def validate_code(repo_root: Path, touched_files: list[str]) -> tuple[bool, str]:
    """Validate modified Python files with py_compile and TS/TSX with tsc --noEmit."""
    py_files = [f for f in touched_files if f.endswith(".py")]
    if py_files:
        cmd = [sys.executable, "-m", "py_compile", *[str(repo_root / f) for f in py_files]]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            return False, f"py_compile failed: {(res.stderr or res.stdout)[-800:]}"

    ts_files = [f for f in touched_files if f.endswith((".ts", ".tsx"))]
    if ts_files:
        local_tsc = repo_root / "remotion" / "node_modules" / ".bin" / "tsc"
        npx_bin = shutil.which("npx")
        if local_tsc.exists():
            cmd = [str(local_tsc), "-p", str(repo_root / "remotion" / "tsconfig.json"), "--noEmit"]
        elif npx_bin:
            cmd = [npx_bin, "tsc", "-p", str(repo_root / "remotion" / "tsconfig.json"), "--noEmit"]
        else:
            return False, "Neither remotion/node_modules/.bin/tsc nor npx found for TypeScript validation."
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            return False, f"tsc validation failed: {(res.stderr or res.stdout)[-1000:]}"

    return True, "ok"


def apply_edits(
    repo_root: Path,
    target_files: list[str],
    instructions: str,
    critic_issues: list[str],
    gemini_api_key: str,
) -> dict[str, Any]:
    """Generate, apply, and validate minimal patches. Auto-rolls back on failure."""
    if not gemini_api_key:
        return {"applied": False, "reason": "GEMINI_API_KEY missing", "touched_files": [], "snapshot": {}}

    clean_targets = [
        f.replace("\\", "/").lstrip("./")
        for f in (target_files or [])
        if f.replace("\\", "/").lstrip("./") in ALLOWED_EDIT_FILES
    ]
    clean_targets = list(dict.fromkeys(clean_targets))[:MAX_TARGET_FILES]
    if not clean_targets:
        return {
            "applied": False,
            "reason": f"No allowlisted target files requested (got {target_files}).",
            "touched_files": [],
            "snapshot": {},
        }

    snapshot = snapshot_files(repo_root, clean_targets)
    if not snapshot:
        return {"applied": False, "reason": "Target files not found on disk.", "touched_files": [], "snapshot": {}}

    files_blob = []
    for rel, content in snapshot.items():
        # Bound prompt size defensively for large files
        snippet = content if len(content) <= 32000 else content[:32000]
        files_blob.append(f"=== FILE: {rel} ===\n{snippet}\n=== END FILE ===")

    prompt = (
        "You are a surgical senior engineer fixing a specific quality defect inside @lyrisongs.\n"
        f"CRITIC ISSUES: {critic_issues}\n"
        f"FIX INSTRUCTIONS: {instructions}\n"
        "RULES:\n"
        "- Return ONLY minimal, exact search/replace patches (NO full-file rewrites unless tiny).\n"
        "- Every `search` block must match the file content verbatim and occur exactly ONCE.\n"
        "- Keep all UTF-8 handling intact (`encoding='utf-8'`).\n"
        "- Never remove safety checks, hard gates, or introduce syntax/TypeScript errors.\n"
        f"- Max {MAX_PATCHES_PER_ROUND} patches total.\n\n"
        + "\n\n".join(files_blob)
        + "\n\nReturn ONLY valid JSON:\n"
        "{\n"
        '  "summary": "1-sentence description of the minimal fix",\n'
        '  "patches": [\n'
        '    {"file": "remotion/src/LyricReel.tsx", "search": "exact old code", "replace": "exact new code"}\n'
        "  ]\n"
        "}"
    )

    try:
        data, model = gemini_generate_json(gemini_api_key, prompt)
    except Exception as exc:  # noqa: BLE001
        return {"applied": False, "reason": f"Gemini patch generation failed: {exc}", "touched_files": [], "snapshot": {}}

    patches = data.get("patches") or []
    if not isinstance(patches, list) or not patches:
        return {"applied": False, "reason": "Gemini returned zero patches.", "touched_files": [], "snapshot": {}}

    working = dict(snapshot)
    applied_count = 0
    touched: list[str] = []

    for patch in patches[:MAX_PATCHES_PER_ROUND]:
        if not isinstance(patch, dict):
            continue
        rel = str(patch.get("file") or "").replace("\\", "/").lstrip("./")
        search = str(patch.get("search") or "")
        replace = str(patch.get("replace") or "")
        if rel not in working or not search or search == replace:
            continue
        count = working[rel].count(search)
        if count != 1:
            print(f"[self_coder] Skipping patch for {rel}: search matched {count} times (must be 1).")
            continue
        working[rel] = working[rel].replace(search, replace, 1)
        applied_count += 1
        if rel not in touched:
            touched.append(rel)

    if applied_count == 0 or not touched:
        return {"applied": False, "reason": "No patch matched uniquely.", "touched_files": [], "snapshot": {}}

    # Write candidate edits & validate
    for rel in touched:
        (repo_root / rel).write_text(working[rel], encoding="utf-8", newline="\n")

    ok, detail = validate_code(repo_root, touched)
    if not ok:
        print(f"[self_coder] Validation FAILED ({detail}) — rolling back automatically.")
        rollback(repo_root, {k: snapshot[k] for k in touched})
        return {
            "applied": False,
            "rolled_back": True,
            "reason": detail,
            "touched_files": [],
            "snapshot": {},
            "model": model,
        }

    print(f"[self_coder] Applied & validated {applied_count} patch(es) across {touched} ({model}).")
    return {
        "applied": True,
        "rolled_back": False,
        "summary": str(data.get("summary") or "Applied minimal self-coding patch."),
        "patch_count": applied_count,
        "touched_files": touched,
        "snapshot": {k: snapshot[k] for k in touched},
        "model": model,
    }
