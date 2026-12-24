"""MatPoisonBench: adversarial attack detection and PQC scaling benchmarks for MatSeal."""

from __future__ import annotations

import hashlib
import json
import math
import random
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel
from pymatgen.core import Composition, Lattice, Structure

from matseal.canonical import canonical_digest, canonicalize_record, parse_structure_input
from matseal.merkle import MerkleProof, ProofStep, build_merkle_tree, generate_proof, verify_proof
from matseal.pqc import (
    PqcAlgorithm,
    generate_keypair,
    sign_envelope,
    verify_envelope,
)
from matseal.weights import load_verified_tensors, seal_tensors


class AttackOutcome(BaseModel):
    """Integrity correctness check against a signed monolithic raw-file SHA-256 baseline."""

    attack_id: str
    attack_name: str
    trials: int
    baseline_detected: int
    matseal_detected: int
    baseline_rate: float
    matseal_rate: float
    monolithic_raw_sha256_detects: bool
    notes: str


class InvarianceOutcome(BaseModel):
    """Benign format/unit repackaging invariance rate."""

    transform_name: str
    trials: int
    raw_hash_preserved: int
    matseal_digest_preserved: int
    raw_rate: float
    matseal_rate: float


class ScalePoint(BaseModel):
    """Measured latency and proof overhead at a specific split size and ML-DSA tier."""

    dataset_size: int
    algorithm: PqcAlgorithm
    canonicalize_ms: float
    merkle_build_ms: float
    sign_ms: float
    verify_pqcrypto_ms: float
    verify_mldsa_ms: float
    single_proof_ms: float
    proof_steps: int
    proof_json_bytes: int
    envelope_json_bytes: int


class BenchReport(BaseModel):
    """Complete reproducible MatPoisonBench evaluation report."""

    dataset_source: str
    record_count: int
    algorithms_tested: list[PqcAlgorithm]
    representation_invariance: list[InvarianceOutcome]
    poison_attacks: list[AttackOutcome]
    scale_benchmarks: list[ScalePoint]
    calibrator_binding_verified: bool


def load_jarvis_records(zip_path: Path, *, limit: int = 5000) -> list[dict[str, Any]]:
    """Load up to ``limit`` valid crystal records from a JARVIS-DFT-3D JSON zip archive."""
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        inner = zf.namelist()[0]
        raw_rows = json.loads(zf.read(inner))

    for row in raw_rows:
        gap = row.get("optb88vdw_bandgap")
        atoms = row.get("atoms")
        formula = row.get("formula")
        if gap is None or not atoms or not formula:
            continue
        try:
            gap_val = float(gap)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(gap_val):
            continue
        records.append(
            {
                "formula": str(formula),
                "property_type": "band_gap",
                "value": gap_val,
                "unit": "eV",
                "method_fidelity": "dft",
                "functional": str(row.get("func") or "optb88vdw").lower(),
                "atoms": atoms,
                "source_id": str(row.get("jid") or ""),
            }
        )
        if len(records) >= limit:
            break
    return records


def load_foundry_records(zip_path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load experimental bandgap records from a Foundry-ML JSON zip archive."""
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        inner = zf.namelist()[0]
        raw_rows = json.loads(zf.read(inner))

    for row in raw_rows:
        comp = row.get("composition")
        gap = row.get("exp_gap")
        if not comp or gap is None:
            continue
        try:
            gap_val = float(gap)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(gap_val):
            continue
        records.append(
            {
                "formula": str(comp),
                "property_type": "band_gap",
                "value": gap_val,
                "unit": "eV",
                "method_fidelity": "experimental",
                "source_id": str(row.get("id") or ""),
            }
        )
        if limit is not None and len(records) >= limit:
            break
    return records


def generate_synthetic_records(count: int = 500, *, seed: int = 42) -> list[dict[str, Any]]:
    """Generate deterministic crystal structure records for reproducible offline benchmarks."""
    rng = random.Random(seed)
    cation_pool = ["Fe", "Ti", "Si", "Al", "Mg", "Zn", "Cu", "Ca"]
    records: list[dict[str, Any]] = []
    for idx in range(count):
        el = cation_pool[idx % len(cation_pool)]
        a = round(3.8 + 0.01 * (idx % 50) + rng.uniform(0.0, 0.05), 4)
        struct = Structure(
            Lattice.cubic(a),
            [el, "O", "O"],
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.5]],
        )
        records.append(
            {
                "formula": struct.composition.reduced_formula,
                "property_type": "band_gap",
                "value": round(0.5 + (idx % 45) * 0.1, 4),
                "unit": "eV",
                "method_fidelity": "dft",
                "functional": "pbe",
                "structure": struct.as_dict(),
                "source_id": f"synth-{idx}",
            }
        )
    return records


def _naive_raw_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_poison_bench(
    records: list[dict[str, Any]],
    *,
    seed: int = 42,
    trials: int = 50,
    calibrator_path: Path | None = None,
) -> tuple[list[InvarianceOutcome], list[AttackOutcome], bool]:
    """Evaluate format invariance and adversarial attack detection against unguarded baselines."""
    if len(records) < 10:
        raise ValueError("MatPoisonBench requires at least 10 records.")

    rng = random.Random(seed)
    sample_count = min(trials, len(records))

    # 1. Benign CIF / POSCAR / meV vs eV / element-order invariance check
    struct_keys = ("structure", "structure_dict", "structure_cif", "atoms")
    struct_indices = [
        i for i, rec in enumerate(records) if any(rec.get(k) is not None for k in struct_keys)
    ]
    invariance_results: list[InvarianceOutcome] = []
    if struct_indices:
        chosen = [struct_indices[i % len(struct_indices)] for i in range(sample_count)]
        raw_preserved = 0
        matseal_preserved = 0
        for idx in chosen:
            rec = records[idx]
            raw_struct = (
                rec.get("structure")
                or rec.get("structure_dict")
                or rec.get("structure_cif")
                or rec.get("atoms")
            )
            struct = parse_structure_input(raw_struct)
            elems = Composition(rec["formula"]).elements
            rev_formula = "".join(
                f"{el.symbol}{int(Composition(rec['formula'])[el])}" for el in reversed(elems)
            )
            variant_a = {
                "formula": rec["formula"],
                "property_type": rec["property_type"],
                "value": float(rec["value"]) * 1000.0,
                "unit": "meV",
                "method_fidelity": rec.get("method_fidelity", "dft"),
                "functional": rec.get("functional", ""),
                "structure": struct.to(fmt="cif"),
            }
            variant_b = {
                "formula": rev_formula,
                "property_type": rec["property_type"],
                "value": float(rec["value"]),
                "unit": "eV",
                "method_fidelity": rec.get("method_fidelity", "dft"),
                "functional": rec.get("functional", ""),
                "structure": struct.to(fmt="poscar"),
            }
            if _naive_raw_sha256(variant_a) == _naive_raw_sha256(variant_b):
                raw_preserved += 1
            if canonical_digest(variant_a) == canonical_digest(variant_b):
                matseal_preserved += 1

        invariance_results.append(
            InvarianceOutcome(
                transform_name="cif_vs_poscar_mev_vs_ev_formula_order",
                trials=sample_count,
                raw_hash_preserved=raw_preserved,
                matseal_digest_preserved=matseal_preserved,
                raw_rate=round(raw_preserved / sample_count, 4),
                matseal_rate=round(matseal_preserved / sample_count, 4),
            )
        )

        # 1b. Primitive/supercell invariance across benign 2x1x1 tilings
        super_candidates = [
            idx
            for idx in struct_indices
            if len(
                parse_structure_input(
                    records[idx].get("structure")
                    or records[idx].get("structure_dict")
                    or records[idx].get("structure_cif")
                    or records[idx].get("atoms")
                )
            )
            <= 20
        ]
        if super_candidates:
            sup_chosen = [super_candidates[i % len(super_candidates)] for i in range(sample_count)]
            sup_raw = 0
            sup_seal = 0
            for idx in sup_chosen:
                rec = records[idx]
                raw_struct = (
                    rec.get("structure")
                    or rec.get("structure_dict")
                    or rec.get("structure_cif")
                    or rec.get("atoms")
                )
                struct = parse_structure_input(raw_struct)
                super_struct = struct * [2, 1, 1]
                base_rec = {
                    "formula": rec["formula"],
                    "property_type": rec["property_type"],
                    "value": float(rec["value"]),
                    "unit": rec["unit"],
                    "method_fidelity": rec.get("method_fidelity", "dft"),
                    "functional": rec.get("functional", ""),
                    "structure": struct.as_dict(),
                }
                super_rec = {
                    **base_rec,
                    "structure": super_struct.as_dict(),
                }
                if _naive_raw_sha256(base_rec) == _naive_raw_sha256(super_rec):
                    sup_raw += 1
                if canonical_digest(base_rec) == canonical_digest(super_rec):
                    sup_seal += 1

            invariance_results.append(
                InvarianceOutcome(
                    transform_name="primitive_vs_2x1x1_supercell",
                    trials=sample_count,
                    raw_hash_preserved=sup_raw,
                    matseal_digest_preserved=sup_seal,
                    raw_rate=round(sup_raw / sample_count, 4),
                    matseal_rate=round(sup_seal / sample_count, 4),
                )
            )

    # Build canonical Merkle tree + ML-DSA-65 signed root for poison suite
    canon_records = [canonicalize_record(r) for r in records]
    digests = [canonical_digest(cr) for cr in canon_records]
    tree = build_merkle_tree(digests)
    kp = generate_keypair("ML-DSA-65")
    signed_root_env = sign_envelope({"merkle_root": tree.root_hex, "tree_size": tree.tree_size}, kp)
    assert verify_envelope(signed_root_env, kp.public_key, expected_key_id=kp.key_id)
    signed_root = str(signed_root_env.payload["merkle_root"])

    # Real cryptographic baseline: ML-DSA-signed monolithic raw archive SHA-256.
    # It verifies intact full-archive downloads, but cannot verify isolated/redacted rows
    # without the whole archive and rejects 100% of benign CIF/POSCAR/unit/supercell conversions.
    raw_archive_payload = {
        "raw_sha256": hashlib.sha256(
            json.dumps(records, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest(),
        "record_count": len(records),
    }
    signed_monolith_env = sign_envelope(raw_archive_payload, kp)
    monolith_ok = verify_envelope(signed_monolith_env, kp.public_key, expected_key_id=kp.key_id)
    assert monolith_ok

    attacks: list[AttackOutcome] = []

    # 2. Correctness test A1: post-signing single-record label modification (+0.05 eV)
    # Without shipping the full monolithic archive, a recipient auditing one disclosed row
    # has no signed proof to validate against in a monolithic-SHA-256 workflow (0/N).
    seal_det = 0
    for idx in rng.sample(range(len(records)), k=sample_count):
        proof = generate_proof(tree, idx, digests[idx])
        poisoned = dict(records[idx])
        poisoned["value"] = float(records[idx]["value"]) + 0.05
        poisoned_digest = canonical_digest(poisoned)
        tampered_proof = MerkleProof(
            leaf_index=proof.leaf_index,
            tree_size=proof.tree_size,
            leaf_digest=poisoned_digest,
            root_hex=proof.root_hex,
            steps=proof.steps,
        )
        if not verify_proof(tampered_proof, expected_root=signed_root):
            seal_det += 1

    attacks.append(
        AttackOutcome(
            attack_id="A1",
            attack_name="post_sign_selective_label_edit (+0.05 eV)",
            trials=sample_count,
            baseline_detected=0,
            matseal_detected=seal_det,
            baseline_rate=0.0,
            matseal_rate=round(seal_det / sample_count, 4),
            monolithic_raw_sha256_detects=True,
            notes=(
                "Correctness check (post-signing). Signed monolithic SHA-256 detects this only "
                "if the full unmodified archive is verified, not for isolated disclosed rows."
            ),
        )
    )

    # 3. Correctness test A2: post-signing unit spoofing (swap unit label eV <-> meV)
    seal_det = 0
    for idx in rng.sample(range(len(records)), k=sample_count):
        proof = generate_proof(tree, idx, digests[idx])
        spoofed = dict(records[idx])
        raw_val = float(records[idx]["value"])
        spoofed["value"] = 2.0 if raw_val == 0.0 else raw_val
        spoofed["unit"] = "meV" if str(records[idx]["unit"]).strip() == "eV" else "eV"
        spoofed_digest = canonical_digest(spoofed)
        spoof_proof = MerkleProof(
            leaf_index=proof.leaf_index,
            tree_size=proof.tree_size,
            leaf_digest=spoofed_digest,
            root_hex=proof.root_hex,
            steps=proof.steps,
        )
        if not verify_proof(spoof_proof, expected_root=signed_root):
            seal_det += 1

    attacks.append(
        AttackOutcome(
            attack_id="A2",
            attack_name="post_sign_unit_spoof (eV/meV flip)",
            trials=sample_count,
            baseline_detected=0,
            matseal_detected=seal_det,
            baseline_rate=0.0,
            matseal_rate=round(seal_det / sample_count, 4),
            monolithic_raw_sha256_detects=True,
            notes=(
                "Correctness check (post-signing). Unit canonicalization binds scaling into leaf "
                "hash; monolithic SHA-256 catches full-file changes but rejects valid conversions."
            ),
        )
    )

    # 4. Correctness test A3: Merkle sibling / second-preimage splice rejection
    seal_det = 0
    for idx in rng.sample(range(len(records)), k=sample_count):
        proof = generate_proof(tree, idx, digests[idx])
        if proof.steps:
            s0 = proof.steps[0]
            alt_hex = ("0" if s0.sibling_hex[0] != "0" else "1") + s0.sibling_hex[1:]
            bad_proof = MerkleProof(
                leaf_index=proof.leaf_index,
                tree_size=proof.tree_size,
                leaf_digest=proof.leaf_digest,
                root_hex=proof.root_hex,
                steps=[ProofStep(position=s0.position, sibling_hex=alt_hex), *proof.steps[1:]],
            )
        else:
            bad_proof = MerkleProof(
                leaf_index=proof.leaf_index,
                tree_size=proof.tree_size,
                leaf_digest="f" * 64,
                root_hex=proof.root_hex,
                steps=[],
            )
        if not verify_proof(bad_proof, expected_root=signed_root):
            seal_det += 1

    attacks.append(
        AttackOutcome(
            attack_id="A3",
            attack_name="merkle_sibling_and_preimage_tamper",
            trials=sample_count,
            baseline_detected=0,
            matseal_detected=seal_det,
            baseline_rate=0.0,
            matseal_rate=round(seal_det / sample_count, 4),
            monolithic_raw_sha256_detects=False,
            notes=(
                "Merkle inclusion integrity check (N/A for monolithic SHA-256, which has no "
                "O(log N) subset proof capability)."
            ),
        )
    )

    # 5. Correctness test A4: safetensors weight + external calibrator.json + dataset root swap
    ckpt_trials = min(20, sample_count)
    monolith_ckpt_det = 0
    seal_det = 0
    calibrator_ok = False
    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        cal_file = tmpdir / "calibrator.json"
        if calibrator_path is not None and calibrator_path.exists():
            cal_bytes = calibrator_path.read_bytes()
        else:
            cal_bytes = json.dumps({"qhat": 0.142, "alpha": 0.1}).encode("utf-8")
        cal_file.write_bytes(cal_bytes)

        tensors = {
            "encoder.weight": np.linspace(-1.0, 1.0, 256, dtype=np.float32).reshape(16, 16),
            "head.bias": np.zeros(4, dtype=np.float32),
        }
        w_path, m_path, _ = seal_tensors(
            tensors,
            out_dir=tmpdir / "sealed",
            keypair=kp,
            model_arch="MatGraphVerify-GNN",
            dataset_merkle_root=signed_root,
            dataset_record_count=len(records),
            calibrator_path=cal_file,
        )
        _, _ = load_verified_tensors(
            m_path,
            kp.public_key,
            calibrator_path=cal_file,
            expected_key_id=kp.key_id,
            expected_dataset_root=signed_root,
        )
        calibrator_ok = True

        original_weights = w_path.read_bytes()
        weights_only_sha256 = hashlib.sha256(original_weights).hexdigest()
        signed_weights_only = sign_envelope({"weights_sha256": weights_only_sha256}, kp)

        for t_idx in range(ckpt_trials):
            mode = t_idx % 3
            if mode == 0:
                mut = bytearray(original_weights)
                mut[-5 - (t_idx % 16)] ^= 0xFF
                w_path.write_bytes(bytes(mut))
                if (
                    verify_envelope(signed_weights_only, kp.public_key)
                    and hashlib.sha256(w_path.read_bytes()).hexdigest() != weights_only_sha256
                ):
                    monolith_ckpt_det += 1
                try:
                    load_verified_tensors(m_path, kp.public_key, calibrator_path=cal_file)
                except ValueError:
                    seal_det += 1
                finally:
                    w_path.write_bytes(original_weights)
            elif mode == 1:
                cal_file.write_bytes(json.dumps({"qhat": 9.99, "alpha": 0.1}).encode("utf-8"))
                # Weights-only file signature cannot detect sidecar calibrator tampering
                try:
                    load_verified_tensors(m_path, kp.public_key, calibrator_path=cal_file)
                except ValueError:
                    seal_det += 1
                finally:
                    cal_file.write_bytes(cal_bytes)
            else:
                # Weights-only file signature cannot detect dataset lineage swap
                stale_root = ("0" if signed_root[0] != "0" else "1") + signed_root[1:]
                try:
                    load_verified_tensors(
                        m_path,
                        kp.public_key,
                        calibrator_path=cal_file,
                        expected_dataset_root=stale_root,
                    )
                except ValueError:
                    seal_det += 1

    attacks.append(
        AttackOutcome(
            attack_id="A4",
            attack_name="checkpoint_weight_calibrator_root_swap",
            trials=ckpt_trials,
            baseline_detected=monolith_ckpt_det,
            matseal_detected=seal_det,
            baseline_rate=round(monolith_ckpt_det / ckpt_trials, 4),
            matseal_rate=round(seal_det / ckpt_trials, 4),
            monolithic_raw_sha256_detects=True,
            notes=(
                "Baseline is a signed weights-only SHA-256: catches weight byte edits (mode 0) "
                "but misses sidecar calibrator tampering and dataset root swaps (modes 1-2)."
            ),
        )
    )

    return invariance_results, attacks, calibrator_ok


def run_scale_bench(
    records: list[dict[str, Any]],
    *,
    sizes: tuple[int, ...] = (100, 500, 1000),
    algorithms: tuple[PqcAlgorithm, ...] = ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87"),
) -> list[ScalePoint]:
    """Measure canonicalization, Merkle tree build/proof, and FIPS 204 sign/verify latency."""
    if not records:
        raise ValueError("Cannot benchmark empty record list.")

    # Pre-materialize canonical digests up to max requested size
    max_n = max(sizes)
    expanded = [records[i % len(records)] for i in range(max_n)]

    keypairs = {alg: generate_keypair(alg) for alg in algorithms}
    points: list[ScalePoint] = []

    for n in sizes:
        subset = expanded[:n]
        t0 = time.perf_counter()
        digests = [canonical_digest(r) for r in subset]
        t_canon = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        tree = build_merkle_tree(digests)
        t_build = (time.perf_counter() - t0) * 1000.0

        mid = n // 2
        t0 = time.perf_counter()
        proof = generate_proof(tree, mid, digests[mid])
        assert verify_proof(proof, expected_root=tree.root_hex)
        t_proof = (time.perf_counter() - t0) * 1000.0
        proof_bytes = len(proof.model_dump_json().encode("utf-8"))

        for alg in algorithms:
            kp = keypairs[alg]
            payload = {"merkle_root": tree.root_hex, "tree_size": n}

            t0 = time.perf_counter()
            env = sign_envelope(payload, kp)
            t_sign = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            ok_pq = verify_envelope(
                env, kp.public_key, expected_key_id=kp.key_id, backend="pqcrypto"
            )
            t_pq = (time.perf_counter() - t0) * 1000.0
            assert ok_pq

            t0 = time.perf_counter()
            ok_py = verify_envelope(env, kp.public_key, expected_key_id=kp.key_id, backend="mldsa")
            t_py = (time.perf_counter() - t0) * 1000.0
            assert ok_py

            points.append(
                ScalePoint(
                    dataset_size=n,
                    algorithm=alg,
                    canonicalize_ms=round(t_canon, 2),
                    merkle_build_ms=round(t_build, 2),
                    sign_ms=round(t_sign, 3),
                    verify_pqcrypto_ms=round(t_pq, 3),
                    verify_mldsa_ms=round(t_py, 3),
                    single_proof_ms=round(t_proof, 3),
                    proof_steps=len(proof.steps),
                    proof_json_bytes=proof_bytes,
                    envelope_json_bytes=len(env.model_dump_json().encode("utf-8")),
                )
            )
    return points


def run_benchmark_suite(
    *,
    jarvis_zip: Path | None = None,
    foundry_zip: Path | None = None,
    calibrator_path: Path | None = None,
    jarvis_limit: int = 2000,
    sizes: tuple[int, ...] = (100, 500, 2000),
    trials: int = 50,
    algorithms: tuple[PqcAlgorithm, ...] = ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87"),
) -> BenchReport:
    """Run the full MatPoisonBench suite on JARVIS/Foundry archives or synthetic structures."""
    records: list[dict[str, Any]] = []
    sources: list[str] = []

    if jarvis_zip is not None and jarvis_zip.exists():
        records.extend(load_jarvis_records(jarvis_zip, limit=jarvis_limit))
        sources.append(f"JARVIS-DFT-3D ({jarvis_zip.name})")
    if foundry_zip is not None and foundry_zip.exists():
        records.extend(load_foundry_records(foundry_zip))
        sources.append(f"Foundry-ML ({foundry_zip.name})")

    if not records:
        records = generate_synthetic_records(max(500, max(sizes)))
        sources.append("synthetic-crystals")

    invariance, attacks, cal_ok = run_poison_bench(
        records,
        trials=trials,
        calibrator_path=calibrator_path,
    )
    scale_pts = run_scale_bench(records, sizes=sizes, algorithms=algorithms)
    return BenchReport(
        dataset_source=" + ".join(sources),
        record_count=len(records),
        algorithms_tested=list(algorithms),
        representation_invariance=invariance,
        poison_attacks=attacks,
        scale_benchmarks=scale_pts,
        calibrator_binding_verified=cal_ok,
    )
