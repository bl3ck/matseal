"""MatSeal: post-quantum provenance and zero-pickle artifact sealing for materials informatics."""

import tomllib
from importlib import metadata
from pathlib import Path

from matseal.bench import (
    BenchReport,
    run_benchmark_suite,
    run_poison_bench,
    run_scale_bench,
)
from matseal.canonical import (
    CanonicalMaterialRecord,
    canonical_digest,
    canonicalize_record,
    canonicalize_structure,
    normalize_quantity,
)
from matseal.merkle import (
    MerkleProof,
    MerkleTree,
    ProofStep,
    build_merkle_tree,
    generate_proof,
    generate_salt,
    salted_leaf_digest,
    verify_proof,
)
from matseal.pqc import (
    KeyPair,
    SignedEnvelope,
    generate_keypair,
    load_public_key,
    load_secret_key,
    save_keypair,
    sign_envelope,
    verify_envelope,
)
from matseal.weights import (
    ModelManifest,
    TensorSpec,
    load_verified_tensors,
    seal_tensors,
)


def _resolve_version() -> str:
    try:
        return metadata.version("matseal")
    except metadata.PackageNotFoundError:
        pass
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / ".git").exists():
        try:
            from setuptools_scm import get_version

            return get_version(root=str(repo_root), fallback_version="0.2.1")
        except Exception:
            pass
    pyproject = repo_root / "pyproject.toml"
    if pyproject.exists():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        version = data.get("tool", {}).get("setuptools_scm", {}).get("fallback_version")
        if isinstance(version, str) and version.strip():
            return version.strip()
    return "0.2.1"


__version__ = _resolve_version()

__all__ = [
    "__version__",
    "BenchReport",
    "CanonicalMaterialRecord",
    "KeyPair",
    "MerkleProof",
    "MerkleTree",
    "ModelManifest",
    "ProofStep",
    "SignedEnvelope",
    "TensorSpec",
    "build_merkle_tree",
    "canonical_digest",
    "canonicalize_record",
    "canonicalize_structure",
    "generate_keypair",
    "generate_proof",
    "generate_salt",
    "load_public_key",
    "load_secret_key",
    "load_verified_tensors",
    "normalize_quantity",
    "run_benchmark_suite",
    "run_poison_bench",
    "run_scale_bench",
    "salted_leaf_digest",
    "save_keypair",
    "seal_tensors",
    "sign_envelope",
    "verify_envelope",
    "verify_proof",
]
