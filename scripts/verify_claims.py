"""
Deterministic Paper-to-Artifact Claim Verifier.
Verifies that every claim in claims_manifest.yaml appears in its cited .tex file
and matches the empirical JSON log within the declared tolerance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import yaml


def _get_nested(data: dict, path: list[str]):
    curr = data
    for key in path:
        if not isinstance(curr, dict) or key not in curr:
            raise KeyError(f"Missing key '{key}' in path {path}")
        curr = curr[key]
    return curr


def verify_manifest(manifest_path: Path, root: Path) -> tuple[int, list[str]]:
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    claims = manifest.get("claims", [])
    failures: list[str] = []
    json_cache: dict[str, dict] = {}
    tex_cache: dict[str, str] = {}

    for c in claims:
        cid = c["id"]
        tex_rel = c["tex_file"]
        tex_lit = c["tex_literal"]
        json_rel = c["json_file"]
        json_path = c["json_path"]
        expected = float(c["expected"])
        tol = float(c.get("tol", 0.0))

        if tex_rel not in tex_cache:
            tex_file = root / tex_rel
            if not tex_file.is_file():
                failures.append(f"[{cid}] Missing TeX file: {tex_rel}")
                continue
            tex_cache[tex_rel] = tex_file.read_text(encoding="utf-8")

        if tex_lit not in tex_cache[tex_rel]:
            failures.append(f"[{cid}] Literal '{tex_lit}' not found in {tex_rel}")

        if json_rel not in json_cache:
            j_file = root / json_rel
            if not j_file.is_file():
                failures.append(f"[{cid}] Missing JSON log: {json_rel}")
                continue
            json_cache[json_rel] = json.loads(j_file.read_text(encoding="utf-8"))

        try:
            actual = float(_get_nested(json_cache[json_rel], json_path))
        except KeyError as exc:
            failures.append(f"[{cid}] {exc} in {json_rel}")
            continue

        diff = abs(actual - expected)
        if diff > tol:
            failures.append(
                f"[{cid}] Value mismatch: expected={expected} (tol={tol}), actual={actual} (diff={diff:.6g})"
            )

    return len(claims), failures


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    manifest_path = root / "claims_manifest.yaml"
    total, failures = verify_manifest(manifest_path, root)
    if failures:
        print(f"FAIL: {len(failures)}/{total} claim checks failed:")
        for msg in failures:
            print(f"  - {msg}")
        return 1
    print(f"PASS: All {total} paper-to-artifact claims verified against logs/ and paper_systems/*.tex.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
