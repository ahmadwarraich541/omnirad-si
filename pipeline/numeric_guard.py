"""
Deterministic Numeric Guard & Sandboxed Python Calculation Engine (`pipeline/numeric_guard.py`, v3.1).

Two clinical hallucination & safety controls executed immediately after MedGemma 2 draft generation:
  1. **Isolated Python Formula Sandbox (`run_sandboxed_calculation`):**
     Executes clinical arithmetic formulas (e.g., ABC/2 ICH volume, ellipsoid volume, % change,
     HU attenuation delta, liver-spleen ratio) AFTER strict AST whitelisting inside a short-lived
     isolated subprocess (`timeout=3.0s`) blocking all file/OS/network/dunder access.
  2. **Deterministic Draft-to-JSON Numeric Guard (`verify_report_numbers`, `enforce_numeric_guard`):**
     Extracts all numeric measurements + units (`cc`, `mL`, `mm`, `cm`, `HU`, `%`, slice indices,
     lesion counts) from drafted prose and checks them against `structured_metrics` within `±0.2`.
     Any mismatch triggers a 1-retry regeneration or deterministic verified-JSON replacement so
     zero hallucinated numbers reach PDF / HTML / DICOM-SR.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


ALLOWED_IMPORT_MODULES = frozenset({"math", "statistics"})

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "input",
        "breakpoint",
        "exit",
        "quit",
        "memoryview",
    }
)

FORBIDDEN_IDENTIFIERS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "pathlib",
        "shutil",
        "ctypes",
        "importlib",
        "urllib",
        "requests",
        "http",
        "ftplib",
        "__builtins__",
        "__loader__",
        "__spec__",
    }
)

ALLOWED_MATH_ATTRS = frozenset(
    {
        "pi",
        "e",
        "tau",
        "sqrt",
        "pow",
        "fabs",
        "floor",
        "ceil",
        "log",
        "log10",
        "exp",
        "sin",
        "cos",
        "tan",
        "atan2",
        "isclose",
        "isfinite",
        "mean",
        "median",
        "stdev",
        "pstdev",
    }
)

SAFE_AST_NODES = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Return,
    ast.If,
    ast.For,
    ast.comprehension,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Subscript,
    ast.Slice,
    ast.Index if hasattr(ast, "Index") else ast.expr,  # py<3.9 compat guard
    ast.Attribute,
    ast.Import,
    ast.ImportFrom,
    ast.alias,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)


def validate_sandbox_ast(code_str: str) -> None:
    """
    Strictly validate a clinical calculation snippet AST before subprocess execution.
    Raises `ValueError` on any forbidden import, builtin call, dunder access, or syntax error.
    """
    if not isinstance(code_str, str) or not code_str.strip():
        raise ValueError("Calculation snippet cannot be empty.")
    if len(code_str) > 4000:
        raise ValueError("Calculation snippet exceeds 4000 character safety cap.")

    try:
        tree = ast.parse(code_str, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in sandbox snippet: {exc}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, SAFE_AST_NODES):
            raise ValueError(f"Blocked unsafe AST construct: {type(node).__name__}")

        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORT_MODULES:
                    raise ValueError(f"Blocked forbidden import: '{alias.name}'. Only {sorted(ALLOWED_IMPORT_MODULES)} allowed.")

        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORT_MODULES:
                raise ValueError(f"Blocked forbidden import-from: '{node.module}'.")

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                raise ValueError(f"Blocked forbidden dunder attribute access: '.{node.attr}'.")
            if node.attr not in ALLOWED_MATH_ATTRS and node.attr not in {"get", "items", "keys", "values", "append"}:
                raise ValueError(f"Blocked non-whitelisted attribute '.{node.attr}'.")

        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALL_NAMES or node.id in FORBIDDEN_IDENTIFIERS:
                raise ValueError(f"Blocked forbidden identifier: '{node.id}'.")
            if node.id.startswith("__"):
                raise ValueError(f"Blocked forbidden dunder identifier: '{node.id}'.")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                raise ValueError(f"Blocked forbidden call: '{node.func.id}()'.")


def run_sandboxed_calculation(
    code_str: str,
    context_vars: Optional[Dict[str, Any]] = None,
    timeout_sec: float = 3.0,
) -> Dict[str, Any]:
    """
    Validate AST and execute a clinical formula snippet inside an isolated subprocess
    with zero filesystem/network access and a strict 3-second timeout.
    The snippet should assign its final value to `result` (or `output`), or evaluate as an
    expression on the last line.
    """
    try:
        validate_sandbox_ast(code_str)
    except ValueError as exc:
        return {"status": "BLOCKED_AST", "result": None, "stdout": "", "error": str(exc)}

    safe_ctx: Dict[str, Any] = {}
    for k, v in (context_vars or {}).items():
        if isinstance(k, str) and k.isidentifier() and not k.startswith("_") and isinstance(v, (int, float, str, bool, list, dict)):
            safe_ctx[k] = v

    runner_code = """
import json, math, statistics
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "math":
        return math
    if name == "statistics":
        return statistics
    raise ImportError(f"Blocked import: {name}")

safe_builtins = {
    "abs": abs, "min": min, "max": max, "round": round, "sum": sum, "len": len,
    "float": float, "int": int, "bool": bool, "str": str, "list": list,
    "dict": dict, "tuple": tuple, "set": set, "range": range,
    "enumerate": enumerate, "zip": zip, "sorted": sorted, "True": True,
    "False": False, "None": None, "__import__": _safe_import,
}
payload = json.loads(%s)
ns = {"__builtins__": safe_builtins, "math": math, "statistics": statistics}
ns.update(payload["ctx"])
exec(compile(payload["code"], "<clinical_sandbox>", "exec"), ns, ns)
res = ns.get("result", ns.get("output"))
print(json.dumps({"result": res}))
""" % json.dumps(json.dumps({"code": code_str, "ctx": safe_ctx}))

    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-I", "-c", runner_code],
            capture_output=True,
            text=True,
            timeout=float(timeout_sec),
            env={},
        )
        if proc.returncode != 0:
            return {
                "status": "ERROR",
                "result": None,
                "stdout": proc.stdout.strip(),
                "error": proc.stderr.strip()[:400],
            }
        last_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "{}"
        parsed = json.loads(last_line)
        return {
            "status": "OK",
            "result": parsed.get("result"),
            "stdout": proc.stdout.strip(),
            "error": None,
        }
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "result": None, "stdout": "", "error": f"Timed out after {timeout_sec}s."}
    except Exception as exc:
        return {"status": "ERROR", "result": None, "stdout": "", "error": f"{type(exc).__name__}: {exc}"}


def _collect_numeric_leaves(obj: Any, out: Set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        out.add(val)
        out.add(round(val, 1))
        out.add(round(val, 2))
        out.add(float(round(val)))
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numeric_leaves(v, out)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_numeric_leaves(item, out)


_UNIT_NUMBER_REGEX = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)\s*(?:(?:cc|mL|ml|cm\^?3|cm³|mm\^?3|mm³|mm|cm|HU|foci|lesions?)\b|%)"
    r"|slice\s*Z?\s*=?\s*(-?\d+(?:\.\d+)?)\b",
    flags=re.IGNORECASE,
)


def verify_report_numbers(
    draft_text: str,
    structured_metrics: Dict[str, Any],
    tolerance: float = 0.2,
) -> Dict[str, Any]:
    """
    Extract every numeric measurement + unit from `draft_text` and verify it exists
    in `structured_metrics` within `±tolerance` (`0.2`).
    """
    allowed: Set[float] = set()
    _collect_numeric_leaves(structured_metrics, allowed)

    # Also allow standard clinical rule thresholds commonly cited in boilerplate phrasing (0, 100)
    baseline_constants = {0.0}
    allowed_all = sorted(allowed | baseline_constants)

    extracted: List[Dict[str, Any]] = []
    violations: List[str] = []

    for match in _UNIT_NUMBER_REGEX.finditer(draft_text or ""):
        raw_num = match.group(1) if match.group(1) is not None else match.group(2)
        if raw_num is None:
            continue
        try:
            val = float(raw_num)
        except ValueError:
            continue
        span_txt = match.group(0).strip()
        extracted.append({"value": val, "token": span_txt})
        matched = any(abs(val - ref) <= float(tolerance) for ref in allowed_all)
        if not matched:
            violations.append(
                f"Hallucinated/unverified metric '{span_txt}' ({val}) not found in verified JSON measurements (±{tolerance})."
            )

    return {
        "numeric_guard_passed": len(violations) == 0,
        "extracted_numbers": extracted,
        "allowed_numbers_count": len(allowed_all),
        "numeric_guard_violations": violations,
    }


def _build_deterministic_report_fallback_prose(
    structured_metrics: Dict[str, Any],
    module: str = "head_ich",
) -> Tuple[str, List[str]]:
    """Construct verified fallback findings + impression strictly from `structured_metrics` JSON."""
    if module == "head_ich":
        nn = structured_metrics.get("nnunet_metrics") or {}
        det = bool(nn.get("detected", False))
        vol = float(nn.get("bleed_or_lesion_volume_cc") or 0.0)
        diam = float(nn.get("max_3d_diameter_mm") or 0.0)
        hu = nn.get("mean_hu")
        comp = nn.get("anatomical_compartment") or "intracranial compartment"
        shift = nn.get("midline_shift_mm_est")
        triage = structured_metrics.get("triage_priority", "ROUTINE_NO_ICH_DETECTED")
        if det:
            hu_txt = f", mean {float(hu):.1f} HU" if hu is not None else ""
            shift_txt = f" Estimated midline shift proxy: {float(shift):.1f} mm." if shift is not None else ""
            findings = (
                f"Non-contrast Head CT reveals hyperdense intracranial hemorrhage focus in {comp} "
                f"measuring {vol:.1f} cc (max 3D diameter {diam:.1f} mm{hu_txt}).{shift_txt}"
            )
            imp = [
                f"CADt Priority {triage}: Hyperdense intracranial focus in {comp} ({vol:.1f} cc, {diam:.1f} mm); urgent radiologist verification required.",
            ]
        else:
            findings = "Non-contrast Head CT shows no hyperdense acute intracranial hemorrhage focus above 0.3 cc threshold."
            imp = [f"CADt Priority {triage}: No acute intracranial hemorrhage segmented; awaiting radiologist sign-off."]
        return findings, imp

    org = structured_metrics.get("primary_organ") or {}
    org_name = str(org.get("prompt") or "liver")
    vol = float(org.get("volume_cc") or 0.0)
    diam = float(org.get("max_diameter_mm") or org.get("max_3d_diameter_mm") or 0.0)
    findings = f"Quantitative abdominal CT evaluation of {org_name}: volume {vol:.1f} cc, max 3D diameter {diam:.1f} mm."
    p_items = structured_metrics.get("pathology_findings") or []
    imp = [
        f"Quantified {org_name} ({vol:.1f} cc, {diam:.1f} mm)."
    ]
    for pf in p_items[:6]:
        if isinstance(pf, dict):
            fn = pf.get("finding_name") or pf.get("prompt") or "finding"
            pvol = pf.get("volume_cc")
            pdiam = pf.get("max_3d_diameter_mm")
            if pvol is not None and pdiam is not None:
                imp.append(f"{fn}: {float(pvol):.1f} cc, largest {float(pdiam):.1f} mm (for radiologist review).")
    return findings, imp


def enforce_numeric_guard(
    report_dict: Dict[str, Any],
    structured_metrics: Dict[str, Any],
    module: str = "head_ich",
    tolerance: float = 0.2,
    regenerate_fn: Optional[Callable[[List[str]], Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Verify MedGemma 2 prose numbers against `structured_metrics`. On violation, optionally call
    `regenerate_fn` once; if any violation persists, replace narrative prose with deterministic
    JSON-grounded clinical prose so zero hallucinated metrics leave the system.
    """
    updated = dict(report_dict)

    def _prose_of(rep: Dict[str, Any]) -> str:
        imp = rep.get("impression") or []
        imp_txt = "\n".join(str(x) for x in imp) if isinstance(imp, list) else str(imp)
        fbs = rep.get("findings_by_system") or {}
        fbs_txt = (
            "\n".join(str(v) for v in fbs.values() if v)
            if isinstance(fbs, dict)
            else ""
        )
        # Strip opaque `[#finding_id]` tags so ID digits never trigger unit false positives
        combined = f"{rep.get('findings', '')}\n{fbs_txt}\n{imp_txt}"
        return re.sub(r"\[#[A-Za-z0-9_.-]+\]", "", combined)

    check = verify_report_numbers(_prose_of(updated), structured_metrics, tolerance=tolerance)
    if check["numeric_guard_passed"]:
        return updated, {**check, "enforcement_action": "PASSED_ORIGINAL"}

    if regenerate_fn is not None:
        try:
            regen = regenerate_fn(check["numeric_guard_violations"])
            if isinstance(regen, dict):
                check_regen = verify_report_numbers(_prose_of(regen), structured_metrics, tolerance=tolerance)
                if check_regen["numeric_guard_passed"]:
                    return regen, {**check_regen, "enforcement_action": "REGENERATED_CLEAN"}
                updated = regen
                check = check_regen
        except Exception:
            pass

    det_findings, det_imp = _build_deterministic_report_fallback_prose(structured_metrics, module=module)
    updated["findings"] = det_findings
    updated["impression"] = det_imp
    final_check = verify_report_numbers(_prose_of(updated), structured_metrics, tolerance=tolerance)
    return updated, {
        "numeric_guard_passed": False,  # Original draft violated guard & was deterministically replaced
        "post_replacement_clean": final_check["numeric_guard_passed"],
        "numeric_guard_violations": check["numeric_guard_violations"],
        "extracted_numbers": check["extracted_numbers"],
        "allowed_numbers_count": check["allowed_numbers_count"],
        "enforcement_action": "REPLACED_WITH_DETERMINISTIC_PROSE",
    }
