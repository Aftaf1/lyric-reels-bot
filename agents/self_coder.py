"""Self-Coding Agent with 429/503 model fallback, structural TSX patch guards, and rollback.

When the Vision Critic scores a render below the locked thresholds (or fails Blind Parity)
and sets `needs_code_edit=True`, this agent reads the targeted source files (without
mid-JSX truncation), asks Gemini across a fallback model chain for safe minimal
search/replace patches, validates delimiter & JSX tag balance before writing to disk,
validates with `python -m py_compile` and `tsc --noEmit`, and rolls back automatically
on any error or score regression.
"""

from __future__ import annotations

from pathlib import Path
import re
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

SELF_CODER_MODEL_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]

MAX_PATCHES_PER_ROUND = 6
MAX_TARGET_FILES = 3
MAX_FILE_PROMPT_CHARS = 64000
_JSX_PAIRED_TAGS = ("AbsoluteFill", "div", "svg", "g", "span")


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


def _build_file_snippet(content: str, instructions: str, critic_issues: list[str], max_chars: int = MAX_FILE_PROMPT_CHARS) -> str:
    """Return full file content when within budget, or keyword-centered windows without cutting silently."""
    if len(content) <= max_chars:
        return content
    lines = content.splitlines(keepends=True)
    keywords = set(re.findall(r"[A-Za-z_]{4,}", f"{instructions} {' '.join(critic_issues)}"))
    hit_indices = [
        i for i, line in enumerate(lines)
        if any(kw in line for kw in keywords if kw not in {"remotion", "LyricReel", "agents", "render", "score", "failed"})
    ]
    if not hit_indices:
        head_budget = int(max_chars * 0.45)
        tail_budget = max_chars - head_budget
        return content[:head_budget] + "\n/* ... [MIDDLE OMITTED FOR LENGTH] ... */\n" + content[-tail_budget:]

    keep: set[int] = set()
    # Always retain imports/top definitions and final return/export lines.
    keep.update(range(min(40, len(lines))))
    keep.update(range(max(0, len(lines) - 80), len(lines)))
    for idx in hit_indices[:12]:
        keep.update(range(max(0, idx - 30), min(len(lines), idx + 31)))

    out_parts: list[str] = []
    last_i = -2
    total_len = 0
    for i in sorted(keep):
        if i > last_i + 1:
            sep = f"\n/* ... [lines {last_i + 2}-{i} omitted] ... */\n"
            out_parts.append(sep)
            total_len += len(sep)
        line = lines[i]
        if total_len + len(line) > max_chars:
            break
        out_parts.append(line)
        total_len += len(line)
        last_i = i
    return "".join(out_parts)


def _js_delimiter_balance(text: str) -> tuple[int, int, int, int]:
    """Count (), [], {} balance skipping JS/TS comments and string literals.

    Returns (paren_bal, bracket_bal, brace_bal, min_negative_depth).
    """
    paren = 0
    bracket = 0
    brace = 0
    min_depth = 0
    i = 0
    n = len(text)
    in_single = False
    in_double = False
    in_template = False
    in_line_comment = False
    in_block_comment = False
    template_brace_stack: list[int] = []

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_single:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if in_template:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "`":
                in_template = False
                i += 1
                continue
            if ch == "$" and nxt == "{":
                template_brace_stack.append(brace)
                brace += 1
                in_template = False
                i += 2
                continue
            i += 1
            continue

        # Normal code state
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "`":
            in_template = True
            i += 1
            continue

        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
            min_depth = min(min_depth, paren)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
            min_depth = min(min_depth, bracket)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
            if template_brace_stack and brace == template_brace_stack[-1]:
                template_brace_stack.pop()
                in_template = True
            else:
                min_depth = min(min_depth, brace)
        i += 1

    return paren, bracket, brace, min_depth


def _jsx_tag_delta(text: str) -> dict[str, int]:
    """Return net (open - close) counts for common JSX container tags."""
    deltas: dict[str, int] = {}
    for tag in _JSX_PAIRED_TAGS:
        closes = len(re.findall(rf"</\s*{tag}\s*>", text))
        opens_all = re.findall(rf"<{tag}(?=[\s>/])(?:[^>\"']|\"[^\"]*\"|'[^']*')*>", text)
        opens = sum(1 for m in opens_all if not m.rstrip().endswith("/>"))
        deltas[tag] = opens - closes
    return deltas


def _validate_tsx_patch(
    old_content: str,
    new_content: str,
    search: str,
    replace: str,
    rel_path: str,
) -> tuple[bool, str]:
    """Guard against truncated or brace/JSX-corrupting patches before writing TS/TSX files."""
    if not rel_path.endswith((".ts", ".tsx", ".js", ".mjs")):
        return True, "ok"

    # Reject multi-line patches that start/end mid-line inside an existing statement
    if "\n" in search:
        idx = old_content.find(search)
        if idx > 0 and old_content[idx - 1] != "\n":
            line_start = old_content.rfind("\n", 0, idx) + 1
            if old_content[line_start:idx].strip():
                return False, "multi-line search starts mid-line (missing leading line context)"
        end_idx = idx + len(search)
        if end_idx < len(old_content) and old_content[end_idx] != "\n":
            line_end = old_content.find("\n", end_idx)
            tail = old_content[end_idx:] if line_end == -1 else old_content[end_idx:line_end]
            if tail.strip():
                return False, "multi-line search ends mid-line (missing trailing line context)"

    s_p, s_b, s_c, _ = _js_delimiter_balance(search)
    r_p, r_b, r_c, _ = _js_delimiter_balance(replace)
    if (s_p, s_b, s_c) != (r_p, r_b, r_c):
        n_p, n_b, n_c, n_min = _js_delimiter_balance(new_content)
        if (n_p, n_b, n_c) != (0, 0, 0) or n_min < 0:
            return (
                False,
                f"unbalanced delimiter delta search=({s_p},{s_b},{s_c}) vs replace=({r_p},{r_b},{r_c}) "
                f"leaving file balance=({n_p},{n_b},{n_c}) min_depth={n_min}",
            )

    if rel_path.endswith(".tsx"):
        s_tags = _jsx_tag_delta(search)
        r_tags = _jsx_tag_delta(replace)
        bad_tags = [t for t in _JSX_PAIRED_TAGS if s_tags[t] != r_tags[t]]
        if bad_tags:
            full_tags = _jsx_tag_delta(new_content)
            still_bad = {t: full_tags[t] for t in bad_tags if full_tags[t] != 0}
            if still_bad:
                return False, f"unbalanced JSX tag delta {still_bad}"

    # Verify overall file didn't become unbalanced even if patch delta matched
    f_p, f_b, f_c, f_min = _js_delimiter_balance(new_content)
    if (f_p, f_b, f_c) != (0, 0, 0) or f_min < 0:
        old_p, old_b, old_c, old_min = _js_delimiter_balance(old_content)
        if (old_p, old_b, old_c) == (0, 0, 0) and old_min >= 0:
            return (
                False,
                f"patch corrupted file delimiter balance to ({f_p},{f_b},{f_c}) min_depth={f_min}",
            )

    return True, "ok"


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
    model_chain: list[str] | None = None,
) -> dict[str, Any]:
    """Generate, structurally verify, apply, and compile-validate minimal patches. Auto-rolls back on failure."""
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
        snippet = _build_file_snippet(content, instructions, critic_issues, max_chars=MAX_FILE_PROMPT_CHARS)
        files_blob.append(f"=== FILE: {rel} ===\n{snippet}\n=== END FILE ===")

    prompt = (
        "You are a surgical senior engineer fixing a specific quality defect inside @lyrisongs.\n"
        f"CRITIC ISSUES: {critic_issues}\n"
        f"FIX INSTRUCTIONS: {instructions}\n"
        "RULES:\n"
        "- Return ONLY minimal, exact search/replace patches (NO full-file rewrites unless tiny).\n"
        "- Every `search` block must match the file content verbatim and occur exactly ONCE.\n"
        "- For `.ts`/`.tsx` patches, include 2-3 FULL surrounding context lines (including matching opening/closing braces and JSX tags) in both `search` and `replace`. Never omit closing braces or tags, and never start/end mid-line on a multi-line patch.\n"
        "- Keep all UTF-8 handling intact (`encoding='utf-8'`).\n"
        "- Never remove safety checks, hard gates, or locked thresholds, or introduce syntax/TypeScript errors.\n"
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

    chain = list(dict.fromkeys(model_chain or SELF_CODER_MODEL_CHAIN))
    try:
        data, model = gemini_generate_json(
            gemini_api_key,
            prompt,
            preferred_model=chain[0],
            model_candidates=chain,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[self_coder] Patch generation skipped across fallback chain {chain}: {exc}")
        return {
            "applied": False,
            "reason": f"Gemini patch generation failed across {chain}: {exc}",
            "touched_files": [],
            "snapshot": {},
        }

    patches = data.get("patches") or []
    if not isinstance(patches, list) or not patches:
        return {"applied": False, "reason": "Gemini returned zero patches.", "touched_files": [], "snapshot": {}}

    working = dict(snapshot)
    applied_count = 0
    touched: list[str] = []
    skipped_reasons: list[str] = []

    for patch in patches[:MAX_PATCHES_PER_ROUND]:
        if not isinstance(patch, dict):
            continue
        rel = str(patch.get("file") or "").replace("\\", "/").lstrip("./")
        search = str(patch.get("search") or "")
        replace = str(patch.get("replace") or "")
        if rel not in working or not search or search == replace:
            continue

        cur_text = working[rel]
        count = cur_text.count(search)
        if count == 0 and "\r\n" in search:
            norm_search = search.replace("\r\n", "\n")
            if cur_text.count(norm_search) == 1:
                search = norm_search
                replace = replace.replace("\r\n", "\n")
                count = 1
        if count != 1:
            msg = f"search matched {count} times (must be 1)"
            print(f"[self_coder] Skipping patch for {rel}: {msg}.")
            skipped_reasons.append(f"{rel}: {msg}")
            continue

        candidate_text = cur_text.replace(search, replace, 1)
        safe_ok, safe_reason = _validate_tsx_patch(cur_text, candidate_text, search, replace, rel)
        if not safe_ok:
            print(f"[self_coder] Rejecting unsafe patch for {rel}: {safe_reason}.")
            skipped_reasons.append(f"{rel}: {safe_reason}")
            continue

        working[rel] = candidate_text
        applied_count += 1
        if rel not in touched:
            touched.append(rel)

    if applied_count == 0 or not touched:
        detail = "; ".join(skipped_reasons) if skipped_reasons else "No patch matched uniquely."
        return {
            "applied": False,
            "reason": f"No valid patch applied ({detail}).",
            "touched_files": [],
            "snapshot": {},
            "model": model,
        }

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
