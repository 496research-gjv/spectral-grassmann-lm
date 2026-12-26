"""
Pytest wrapper for deterministic paper-to-artifact claim & fact verification.
"""
from pathlib import Path
from scripts.verify_claims import verify_manifest
from scripts.audit_paper_facts import audit_all


def test_claims_manifest_matches_logs_and_tex():
    root = Path(__file__).resolve().parent.parent
    total, failures = verify_manifest(root / "claims_manifest.yaml", root)
    assert total > 0, "claims_manifest.yaml must contain at least one claim"
    assert not failures, "Claim verification failed:\n" + "\n".join(failures)


def test_paper_facts_and_primer_sync():
    root = Path(__file__).resolve().parent.parent
    total, failures = audit_all(root)
    assert total > 0, "audit_paper_facts.py must execute at least one check"
    assert not failures, "Paper fact audit failed:\n" + "\n".join(failures)
