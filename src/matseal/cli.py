"""Command-line interface for MatSeal post-quantum provenance and model sealing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as load_safetensors_numpy

from matseal.bench import run_benchmark_suite
from matseal.canonical import CanonicalMaterialRecord, canonical_digest, canonicalize_record
from matseal.merkle import (
    MerkleProof,
    build_merkle_tree,
    generate_proof,
    generate_salt,
    salted_leaf_digest,
    verify_proof,
)
from matseal.pqc import (
    SignedEnvelope,
    generate_keypair,
    load_public_key,
    load_secret_key,
    save_keypair,
    sign_envelope,
    verify_envelope,
)
from matseal.weights import load_verified_tensors, seal_tensors

_DATASET_V1 = "matseal-dataset-v1"  # unsalted leaves; verification only
_DATASET_V2 = "matseal-dataset-v2"  # each leaf is salted with a per-record random value


def _load_records(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Load JSON (dict or list) or JSONL records, returning (records, was_single_dict)."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return [], False
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()], False
    parsed = json.loads(raw)
    if isinstance(parsed, dict):
        return [parsed], True
    if isinstance(parsed, list):
        return parsed, False
    raise ValueError(f"Expected JSON object, JSON array, or JSONL in {path}")


def _load_weights_file(path: Path) -> dict[str, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        return load_safetensors_numpy(str(path))
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    raise ValueError(f"Unsupported weights file extension '{suffix}'; use .safetensors or .npz")


def _cmd_keygen(args: argparse.Namespace) -> int:
    kp = generate_keypair(args.algorithm)
    pub_path, sec_path = save_keypair(kp, args.out_dir, prefix=args.prefix)
    print(
        json.dumps(
            {
                "algorithm": kp.algorithm,
                "key_id": kp.key_id,
                "public_key_path": str(pub_path),
                "secret_key_path": str(sec_path),
            },
            indent=2,
        )
    )
    return 0


def _cmd_digest(args: argparse.Namespace) -> int:
    records, was_single = _load_records(args.input)
    results = []
    for rec in records:
        canon = canonicalize_record(rec, include_source_id=args.include_source_id)
        digest = canonical_digest(canon, include_source_id=args.include_source_id)
        results.append(
            {
                "canonical_record": canon.model_dump(mode="json"),
                "canonical_digest": digest,
            }
        )
    output: Any = results[0] if was_single and len(results) == 1 else results
    print(json.dumps(output, indent=2))
    return 0


def _cmd_sign_dataset(args: argparse.Namespace) -> int:
    raw_records, _ = _load_records(args.records)
    if not raw_records:
        raise ValueError("Cannot sign an empty dataset.")
    kp = load_secret_key(args.secret_key)

    canon_records = [
        canonicalize_record(rec, include_source_id=args.include_source_id) for rec in raw_records
    ]
    salts = [generate_salt() for _ in canon_records]
    digests = [
        salted_leaf_digest(canonical_digest(cr, include_source_id=args.include_source_id), salt)
        for cr, salt in zip(canon_records, salts, strict=True)
    ]
    tree = build_merkle_tree(digests)

    payload = {
        "schema_version": _DATASET_V2,
        "dataset_name": args.dataset_name,
        "tree_size": tree.tree_size,
        "merkle_root": tree.root_hex,
        "include_source_id": args.include_source_id,
    }
    envelope = sign_envelope(payload, kp)

    entries = []
    for idx, (cr, salt, digest) in enumerate(zip(canon_records, salts, digests, strict=True)):
        proof = generate_proof(tree, idx, digest)
        entries.append(
            {
                "leaf_index": idx,
                "record": cr.model_dump(mode="json"),
                "salt": salt,
                "leaf_digest": digest,
                "proof": proof.model_dump(mode="json"),
            }
        )

    bundle = {
        "envelope": envelope.model_dump(mode="json"),
        "records": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "bundle_path": str(args.out),
                "dataset_name": args.dataset_name,
                "tree_size": tree.tree_size,
                "merkle_root": tree.root_hex,
                "key_id": kp.key_id,
                "algorithm": kp.algorithm,
            },
            indent=2,
        )
    )
    return 0


def _cmd_export_subset(args: argparse.Namespace) -> int:
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    envelope = bundle["envelope"]
    entries = bundle["records"]
    matched = [entry for entry in entries if entry["record"].get("reduced_formula") == args.formula]
    if not matched:
        raise ValueError(f"No records matched reduced formula '{args.formula}' in {args.bundle}")

    subset_bundle = {
        "envelope": envelope,
        "records": matched,
        "subset_formula": args.formula,
        "disclosed_count": len(matched),
        "total_tree_size": int(envelope["payload"]["tree_size"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(subset_bundle, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "subset_path": str(args.out),
                "formula": args.formula,
                "disclosed_count": len(matched),
                "total_tree_size": int(envelope["payload"]["tree_size"]),
                "merkle_root": envelope["payload"]["merkle_root"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_verify_subset(args: argparse.Namespace) -> int:
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    _, key_id, public_key = load_public_key(args.public_key)
    expected_key_id = args.expected_key_id or key_id
    envelope = SignedEnvelope.model_validate(bundle["envelope"])
    if not verify_envelope(
        envelope,
        public_key,
        expected_key_id=expected_key_id,
        backend=args.backend,
    ):
        raise ValueError("Dataset ML-DSA signature verification failed.")

    payload = envelope.payload
    dataset_schema = payload.get("schema_version")
    if dataset_schema not in (_DATASET_V1, _DATASET_V2):
        raise ValueError(f"Unsupported dataset schema version: {dataset_schema}")
    merkle_root = payload["merkle_root"]
    tree_size = int(payload["tree_size"])
    include_source_id = bool(payload.get("include_source_id", False))

    entries = bundle["records"]
    if args.formula:
        entries = [e for e in entries if e["record"].get("reduced_formula") == args.formula]

    verified_indices: list[int] = []
    seen_indices: set[int] = set()
    for entry in entries:
        canon_rec = CanonicalMaterialRecord.model_validate(entry["record"])
        recomputed = canonical_digest(canon_rec, include_source_id=include_source_id)
        if dataset_schema == _DATASET_V2:
            if not entry.get("salt"):
                raise ValueError(f"Missing leaf salt at index {entry['leaf_index']}")
            recomputed = salted_leaf_digest(recomputed, entry["salt"])
        if recomputed != entry["leaf_digest"]:
            raise ValueError(
                f"Leaf digest mismatch at index {entry['leaf_index']}: "
                f"{recomputed} != {entry['leaf_digest']}"
            )
        proof = MerkleProof.model_validate(entry["proof"])
        if proof.leaf_index != entry["leaf_index"]:
            raise ValueError(
                f"Entry leaf index {entry['leaf_index']} does not match proof index "
                f"{proof.leaf_index}"
            )
        if proof.leaf_digest != recomputed or not verify_proof(
            proof, expected_root=merkle_root, expected_tree_size=tree_size
        ):
            raise ValueError(f"Merkle proof failed at leaf index {proof.leaf_index}")
        if proof.leaf_index in seen_indices:
            raise ValueError(f"Duplicate leaf index {proof.leaf_index} in bundle")
        seen_indices.add(proof.leaf_index)
        verified_indices.append(proof.leaf_index)

    print(
        json.dumps(
            {
                "verified": True,
                "signed_at": envelope.authenticated_signed_at,
                "merkle_root": merkle_root,
                "matched_count": len(verified_indices),
                "verified_indices": verified_indices,
            },
            indent=2,
        )
    )
    return 0


def _cmd_seal_model(args: argparse.Namespace) -> int:
    tensors = _load_weights_file(args.weights)
    kp = load_secret_key(args.secret_key)

    dataset_root = args.dataset_root
    dataset_count = args.dataset_count
    if args.dataset_bundle is not None:
        bundle = json.loads(args.dataset_bundle.read_text(encoding="utf-8"))
        payload = bundle["envelope"]["payload"]
        dataset_root = dataset_root or payload.get("merkle_root")
        dataset_count = dataset_count if dataset_count is not None else payload.get("tree_size")

    weights_path, manifest_path, envelope = seal_tensors(
        tensors,
        out_dir=args.out_dir,
        keypair=kp,
        model_arch=args.arch,
        weights_filename=args.weights_filename,
        manifest_filename=args.manifest_filename,
        dataset_merkle_root=dataset_root,
        dataset_record_count=dataset_count,
        calibrator_path=args.calibrator,
    )
    print(
        json.dumps(
            {
                "weights_path": str(weights_path),
                "manifest_path": str(manifest_path),
                "algorithm": envelope.algorithm,
                "key_id": envelope.key_id,
                "dataset_merkle_root": dataset_root,
                "dataset_record_count": dataset_count,
            },
            indent=2,
        )
    )
    return 0


def _cmd_verify_model(args: argparse.Namespace) -> int:
    _, key_id, public_key = load_public_key(args.public_key)
    expected_key_id = args.expected_key_id or key_id
    manifest, tensors = load_verified_tensors(
        args.manifest,
        public_key,
        weights_dir=args.weights_dir,
        calibrator_path=args.calibrator,
        expected_key_id=expected_key_id,
        expected_dataset_root=args.expected_dataset_root,
        backend=args.backend,
    )
    print(
        json.dumps(
            {
                "verified": True,
                "model_arch": manifest.model_arch,
                "weights_sha256": manifest.weights_sha256,
                "dataset_merkle_root": manifest.dataset_merkle_root,
                "dataset_record_count": manifest.dataset_record_count,
                "tensor_names": sorted(tensors.keys()),
            },
            indent=2,
        )
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_benchmark_suite(
        jarvis_zip=args.jarvis_zip,
        foundry_zip=args.foundry_zip,
        calibrator_path=args.calibrator,
        jarvis_limit=args.jarvis_limit,
        sizes=tuple(args.sizes),
        trials=args.trials,
        algorithms=tuple(args.algorithms),
    )
    payload = report.model_dump_json(indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="matseal",
        description="Post-quantum cryptographic provenance and zero-pickle sealing.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_keygen = sub.add_parser("keygen", help="Generate an ML-DSA keypair.")
    p_keygen.add_argument(
        "--algorithm",
        choices=["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"],
        default="ML-DSA-65",
    )
    p_keygen.add_argument("--out-dir", type=Path, default=Path("."))
    p_keygen.add_argument("--prefix", default="matseal")
    p_keygen.set_defaults(func=_cmd_keygen)

    p_digest = sub.add_parser("digest", help="Compute canonical digests for records.")
    p_digest.add_argument("--input", type=Path, required=True)
    p_digest.add_argument("--include-source-id", action="store_true")
    p_digest.set_defaults(func=_cmd_digest)

    p_sign = sub.add_parser(
        "sign-dataset", help="Canonicalize dataset, build Merkle tree, and sign root."
    )
    p_sign.add_argument("--records", type=Path, required=True)
    p_sign.add_argument("--secret-key", type=Path, required=True)
    p_sign.add_argument("--out", type=Path, required=True)
    p_sign.add_argument("--dataset-name", default="materials-dataset")
    p_sign.add_argument("--include-source-id", action="store_true")
    p_sign.set_defaults(func=_cmd_sign_dataset)

    p_export = sub.add_parser(
        "export-subset",
        help="Export a redacted subset bundle containing only records for one formula and proofs.",
    )
    p_export.add_argument("--bundle", type=Path, required=True)
    p_export.add_argument("--formula", required=True)
    p_export.add_argument("--out", type=Path, required=True)
    p_export.set_defaults(func=_cmd_export_subset)

    p_subset = sub.add_parser(
        "verify-subset", help="Verify ML-DSA signature and Merkle proofs for a subset."
    )
    p_subset.add_argument("--bundle", type=Path, required=True)
    p_subset.add_argument("--public-key", type=Path, required=True)
    p_subset.add_argument("--formula", default=None)
    p_subset.add_argument("--expected-key-id", default=None)
    p_subset.add_argument("--backend", choices=["auto", "pqcrypto", "mldsa"], default="auto")
    p_subset.set_defaults(func=_cmd_verify_subset)

    p_seal = sub.add_parser(
        "seal-model", help="Seal model tensors in safetensors and sign an MBOM."
    )
    p_seal.add_argument("--weights", type=Path, required=True)
    p_seal.add_argument("--secret-key", type=Path, required=True)
    p_seal.add_argument("--arch", required=True)
    p_seal.add_argument("--out-dir", type=Path, required=True)
    p_seal.add_argument("--weights-filename", default="model.safetensors")
    p_seal.add_argument("--manifest-filename", default="matseal_mbom.sig.json")
    p_seal.add_argument("--dataset-bundle", type=Path, default=None)
    p_seal.add_argument("--dataset-root", default=None)
    p_seal.add_argument("--dataset-count", type=int, default=None)
    p_seal.add_argument("--calibrator", type=Path, default=None)
    p_seal.set_defaults(func=_cmd_seal_model)

    p_vmodel = sub.add_parser(
        "verify-model", help="Verify ML-DSA MBOM signature, hashes, and load tensors."
    )
    p_vmodel.add_argument("--manifest", type=Path, required=True)
    p_vmodel.add_argument("--public-key", type=Path, required=True)
    p_vmodel.add_argument("--weights-dir", type=Path, default=None)
    p_vmodel.add_argument("--calibrator", type=Path, default=None)
    p_vmodel.add_argument("--expected-key-id", default=None)
    p_vmodel.add_argument("--expected-dataset-root", default=None)
    p_vmodel.add_argument("--backend", choices=["auto", "pqcrypto", "mldsa"], default="auto")
    p_vmodel.set_defaults(func=_cmd_verify_model)

    p_bench = sub.add_parser(
        "bench", help="Run MatPoisonBench adversarial tamper and PQC scaling benchmarks."
    )
    p_bench.add_argument("--jarvis-zip", type=Path, default=None)
    p_bench.add_argument("--foundry-zip", type=Path, default=None)
    p_bench.add_argument("--calibrator", type=Path, default=None)
    p_bench.add_argument("--jarvis-limit", type=int, default=2000)
    p_bench.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 2000])
    p_bench.add_argument("--trials", type=int, default=50)
    p_bench.add_argument(
        "--algorithms",
        nargs="+",
        choices=["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"],
        default=["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"],
    )
    p_bench.add_argument("--out", type=Path, default=None)
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"matseal error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
