"""Unit and end-to-end integration tests for MatSeal."""

from __future__ import annotations

import hashlib
import json
import stat
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from safetensors.numpy import save_file as save_safetensors_numpy

from matseal.bench import BenchReport, generate_synthetic_records, run_poison_bench
from matseal.canonical import (
    STRUCT_V4,
    _symmetry_number,
    canonical_digest,
    canonicalize_record,
    canonicalize_structure,
    normalize_quantity,
)
from matseal.cli import main as cli_main
from matseal.merkle import (
    MerkleProof,
    ProofStep,
    build_merkle_tree,
    generate_proof,
    salted_leaf_digest,
    verify_proof,
)
from matseal.pqc import (
    _DOMAIN_TAG_V1,
    _PQCRYPTO_MAP,
    ENVELOPE_V1,
    PqcAlgorithm,
    generate_keypair,
    load_public_key,
    load_secret_key,
    save_keypair,
    sign_envelope,
    verify_envelope,
)
from matseal.weights import load_verified_tensors, seal_tensors


def _sample_structure() -> Structure:
    lattice = Lattice.cubic(4.2)
    return Structure(
        lattice,
        ["Fe", "Fe", "O", "O", "O"],
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ],
    )


def test_normalize_quantity_units() -> None:
    val_ev, unit_ev = normalize_quantity("band_gap", 1500.0, "meV")
    assert unit_ev == "eV"
    assert val_ev == pytest.approx(1.5, rel=1e-9)

    val_fe, unit_fe = normalize_quantity("formation_energy", -1250.0, "meV / atom")
    assert unit_fe == "eV/atom"
    assert val_fe == pytest.approx(-1.25, rel=1e-9)

    val_dens, unit_dens = normalize_quantity("density", 5240.0, "kg / m ** 3")
    assert unit_dens == "g/cm^3"
    assert val_dens == pytest.approx(5.24, rel=1e-9)

    val_custom, unit_custom = normalize_quantity("custom_prop", 1.2345678, " arb ")
    assert unit_custom == "arb"
    assert val_custom == pytest.approx(1.234568, rel=1e-9)


def test_canonicalize_structure_invariance_across_formats_and_noise() -> None:
    s1 = _sample_structure()
    d1 = canonicalize_structure(s1)
    d_dict = canonicalize_structure(s1.as_dict())
    d_cif = canonicalize_structure(s1.to(fmt="cif"))
    d_poscar = canonicalize_structure(s1.to(fmt="poscar"))

    assert d1 == d_dict == d_cif == d_poscar

    # Small numerical jitter well below rounding tolerance stays canonical.
    s_noisy = Structure(
        Lattice.cubic(4.2 + 1e-7),
        ["Fe", "Fe", "O", "O", "O"],
        [[c + 1e-7 for c in site.frac_coords] for site in s1],
    )
    assert canonicalize_structure(s_noisy) == d1

    # Genuine atomic displacement (0.05 fractional shift) must change the digest.
    s_perturbed = s1.copy()
    s_perturbed.translate_sites([0], [0.05, 0.0, 0.0], frac_coords=True)
    assert canonicalize_structure(s_perturbed) != d1


def test_chiral_enantiomorph_separation() -> None:
    lat = Lattice.hexagonal(4.91, 5.40)
    s_right = Structure.from_spacegroup(
        "P3_121", lat, ["Si", "O"], [[0.47, 0.0, 0.0], [0.41, 0.27, 0.12]]
    )
    s_left = Structure.from_spacegroup(
        "P3_221", lat, ["Si", "O"], [[0.47, 0.0, 0.0], [0.41, 0.27, 0.88]]
    )
    assert s_right.composition.reduced_formula == s_left.composition.reduced_formula
    assert canonicalize_structure(s_right) != canonicalize_structure(s_left)

    # Same-spacegroup chiral mirrors: P2_1 (#4) and P2_12_12_1 (#19)
    p21_r = Structure.from_spacegroup(
        4,
        Lattice.monoclinic(5.1, 6.2, 7.3, 98.0),
        ["Si", "O", "C"],
        [[0.11, 0.23, 0.37], [0.42, 0.61, 0.19], [0.78, 0.15, 0.64]],
    )
    p21_l = Structure(p21_r.lattice, p21_r.species, [[-c for c in f] for f in p21_r.frac_coords])
    assert canonicalize_structure(p21_r) != canonicalize_structure(p21_l)

    p212121_r = Structure.from_spacegroup(
        19,
        Lattice.orthorhombic(5.2, 6.7, 8.1),
        ["Al", "P", "O"],
        [[0.12, 0.29, 0.41], [0.53, 0.17, 0.72], [0.31, 0.64, 0.13]],
    )
    p212121_l = Structure(
        p212121_r.lattice, p212121_r.species, [[-c for c in f] for f in p212121_r.frac_coords]
    )
    assert canonicalize_structure(p212121_r) != canonicalize_structure(p212121_l)

    # Mirror image of an achiral centrosymmetric crystal must match itself
    achiral = _sample_structure()
    achiral_m = Structure(
        achiral.lattice, achiral.species, [[-c for c in f] for f in achiral.frac_coords]
    )
    assert canonicalize_structure(achiral) == canonicalize_structure(achiral_m)


def test_primitive_and_supercell_invariance() -> None:
    fcc_conv = Structure(
        Lattice.cubic(4.08),
        ["Au", "Au", "Au", "Au"],
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
    )
    fcc_prim = fcc_conv.get_primitive_structure()
    assert len(fcc_conv) == 4 and len(fcc_prim) == 1
    assert canonicalize_structure(fcc_conv) == canonicalize_structure(fcc_prim)

    lat = Lattice.hexagonal(4.91, 5.40)
    quartz = Structure.from_spacegroup(
        "P3_121", lat, ["Si", "O"], [[0.47, 0.0, 0.0], [0.41, 0.27, 0.12]]
    )
    assert canonicalize_structure(quartz * [2, 2, 2]) == canonicalize_structure(quartz)

    # Distorted >64-site chiral supercell (> spglib cap) still separates its mirror reflection
    dist_r = (quartz * [2, 2, 2]).copy()
    dist_r.translate_sites([0], [0.02, 0.01, -0.015], frac_coords=True)
    dist_l = Structure(
        dist_r.lattice, dist_r.species, [[-c for c in f] for f in dist_r.frac_coords]
    )
    assert _symmetry_number(dist_r) == 0
    assert canonicalize_structure(dist_r) != canonicalize_structure(dist_l)


def test_canonical_digest_invariance_and_source_id_isolation() -> None:
    s = _sample_structure()
    rec_a = {
        "formula": "O3Fe2",
        "property_type": "band_gap",
        "value": 2100.0,
        "unit": "meV",
        "method_fidelity": "PBE",
        "structure": s.to(fmt="cif"),
        "source_id": "mp-123",
    }
    rec_b = {
        "formula": "Fe4O6",
        "property_type": "band_gap",
        "value": 2.1,
        "unit": "eV",
        "method_fidelity": "PBE",
        "structure": s.to(fmt="poscar"),
        "source_id": "jarvis-999",
    }
    canon_a = canonicalize_record(rec_a)
    canon_b = canonicalize_record(rec_b)
    assert canon_a.reduced_formula == "Fe2O3"
    assert canon_a == canon_b
    assert canonical_digest(rec_a) == canonical_digest(rec_b)
    assert canonical_digest(rec_a, include_source_id=True) != canonical_digest(
        rec_b, include_source_id=True
    )


@pytest.mark.parametrize("size", [1, 3, 5, 8])
def test_merkle_tree_proofs_and_tamper_resistance(size: int) -> None:
    leaves = [
        canonical_digest(
            {
                "formula": f"Fe{idx + 1}O{idx + 2}",
                "property_type": "band_gap",
                "value": 1.0 + 0.25 * idx,
                "unit": "eV",
            }
        )
        for idx in range(size)
    ]
    tree = build_merkle_tree(leaves)
    assert tree.tree_size == size

    for idx, leaf in enumerate(leaves):
        proof = generate_proof(tree, idx, leaf)
        assert verify_proof(proof, expected_root=tree.root_hex)

        # Leaf tamper detection
        tampered_leaf = ("0" if leaf[0] != "0" else "1") + leaf[1:]
        bad_proof = MerkleProof(
            leaf_index=proof.leaf_index,
            tree_size=proof.tree_size,
            leaf_digest=tampered_leaf,
            root_hex=proof.root_hex,
            steps=proof.steps,
        )
        assert not verify_proof(bad_proof, expected_root=tree.root_hex)

    # Wrong expected root fails
    p0 = generate_proof(tree, 0, leaves[0])
    assert not verify_proof(p0, expected_root="f" * 64)

    # Second-preimage sanity: sibling hash modification fails
    if p0.steps:
        step0 = p0.steps[0]
        flipped = ("a" if step0.sibling_hex[0] != "a" else "b") + step0.sibling_hex[1:]
        bad_step_proof = MerkleProof(
            leaf_index=p0.leaf_index,
            tree_size=p0.tree_size,
            leaf_digest=p0.leaf_digest,
            root_hex=p0.root_hex,
            steps=[ProofStep(sibling_hex=flipped, position=step0.position), *p0.steps[1:]],
        )
        assert not verify_proof(bad_step_proof, expected_root=tree.root_hex)


@pytest.mark.parametrize("algorithm", ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"])
def test_pqc_keygen_persistence_and_cross_backend_verify(
    tmp_path: Path, algorithm: PqcAlgorithm
) -> None:
    kp = generate_keypair(algorithm)
    pub_path, sec_path = save_keypair(kp, tmp_path, prefix="lab")

    sec_mode = stat.S_IMODE(sec_path.stat().st_mode)
    assert sec_mode == 0o600

    loaded_alg, loaded_id, loaded_pk = load_public_key(pub_path)
    loaded_kp = load_secret_key(sec_path)
    assert loaded_alg == algorithm
    assert loaded_id == kp.key_id == loaded_kp.key_id
    assert loaded_pk == kp.public_key

    payload = {"dataset_root": "ab" * 32, "count": 42}
    envelope = sign_envelope(payload, loaded_kp)
    assert verify_envelope(envelope, loaded_pk, expected_key_id=loaded_id, backend="pqcrypto")
    assert verify_envelope(envelope, loaded_pk, expected_key_id=loaded_id, backend="mldsa")

    # Payload tamper rejection
    tampered = envelope.model_copy(deep=True)
    tampered.payload["count"] = 999
    assert not verify_envelope(tampered, loaded_pk)

    # Signature bit flip rejection across both backends
    sig_raw = bytearray.fromhex(__import__("base64").b64decode(envelope.signature_b64).hex())
    sig_raw[10] ^= 0xFF
    bad_sig_env = envelope.model_copy(
        update={"signature_b64": __import__("base64").b64encode(bytes(sig_raw)).decode("ascii")}
    )
    assert not verify_envelope(bad_sig_env, loaded_pk, backend="pqcrypto")
    assert not verify_envelope(bad_sig_env, loaded_pk, backend="mldsa")


def test_weights_seal_and_tamper_rejection(tmp_path: Path) -> None:
    kp = generate_keypair("ML-DSA-65")
    calibrator = tmp_path / "calibrator.json"
    calibrator.write_text(json.dumps({"qhat": 0.14}), encoding="utf-8")

    tensors = {
        "layer1.weight": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        "layer1.bias": np.array([0.5, -0.5], dtype=np.float32),
    }
    dataset_root = "cd" * 32

    weights_path, manifest_path, env = seal_tensors(
        tensors,
        out_dir=tmp_path / "artifact",
        keypair=kp,
        model_arch="TestGNN",
        dataset_merkle_root=dataset_root,
        dataset_record_count=10,
        calibrator_path=calibrator,
    )

    manifest, loaded = load_verified_tensors(
        manifest_path,
        kp.public_key,
        calibrator_path=calibrator,
        expected_key_id=kp.key_id,
        expected_dataset_root=dataset_root,
    )
    assert manifest.model_arch == "TestGNN"
    np.testing.assert_allclose(loaded["layer1.weight"], tensors["layer1.weight"])
    np.testing.assert_allclose(loaded["layer1.bias"], tensors["layer1.bias"])

    # Wrong expected dataset root
    with pytest.raises(ValueError, match="does not match expected dataset root"):
        load_verified_tensors(
            manifest_path,
            kp.public_key,
            expected_dataset_root="ef" * 32,
        )

    # Calibrator modification fails
    calibrator.write_text(json.dumps({"qhat": 99.9}), encoding="utf-8")
    with pytest.raises(ValueError, match="Calibrator SHA-256 mismatch"):
        load_verified_tensors(manifest_path, kp.public_key, calibrator_path=calibrator)

    # Restoring calibrator, then tampering weights file fails SHA-256
    calibrator.write_text(json.dumps({"qhat": 0.14}), encoding="utf-8")
    raw_weights = bytearray(weights_path.read_bytes())
    raw_weights[-4] ^= 0x01
    weights_path.write_bytes(bytes(raw_weights))
    with pytest.raises(ValueError, match="Safetensors weights SHA-256 mismatch"):
        load_verified_tensors(manifest_path, kp.public_key, calibrator_path=calibrator)

    # Re-sealing works cleanly when safetensors metadata matches
    assert env.algorithm == "ML-DSA-65"


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    keys_dir = tmp_path / "keys"
    assert cli_main(["keygen", "--out-dir", str(keys_dir), "--prefix", "ci"]) == 0
    capsys.readouterr()

    records_path = tmp_path / "records.jsonl"
    records = [
        {"formula": "O3Fe2", "property_type": "band_gap", "value": 2100.0, "unit": "meV"},
        {"formula": "SiO2", "property_type": "band_gap", "value": 8.9, "unit": "eV"},
        {"formula": "Fe2O3", "property_type": "formation_energy", "value": -1.7, "unit": "eV/atom"},
    ]
    records_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    bundle_path = tmp_path / "dataset_bundle.sig.json"
    assert (
        cli_main(
            [
                "sign-dataset",
                "--records",
                str(records_path),
                "--secret-key",
                str(keys_dir / "ci.sk.json"),
                "--out",
                str(bundle_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "verify-subset",
                "--bundle",
                str(bundle_path),
                "--public-key",
                str(keys_dir / "ci.pk.json"),
                "--formula",
                "Fe2O3",
                "--backend",
                "mldsa",
            ]
        )
        == 0
    )
    subset_out = json.loads(capsys.readouterr().out)
    assert subset_out["verified"] is True
    assert subset_out["matched_count"] == 2
    assert subset_out["verified_indices"] == [0, 2]

    # Export a redacted subset bundle containing ONLY Fe2O3 (excluding SiO2)
    subset_path = tmp_path / "fe2o3_subset.sig.json"
    assert (
        cli_main(
            [
                "export-subset",
                "--bundle",
                str(bundle_path),
                "--formula",
                "Fe2O3",
                "--out",
                str(subset_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    redacted_payload = json.loads(subset_path.read_text(encoding="utf-8"))
    assert len(redacted_payload["records"]) == 2
    assert all(r["record"]["reduced_formula"] == "Fe2O3" for r in redacted_payload["records"])
    assert (
        cli_main(
            [
                "verify-subset",
                "--bundle",
                str(subset_path),
                "--public-key",
                str(keys_dir / "ci.pk.json"),
                "--backend",
                "mldsa",
            ]
        )
        == 0
    )
    redacted_verify = json.loads(capsys.readouterr().out)
    assert redacted_verify["verified"] is True
    assert redacted_verify["matched_count"] == 2

    raw_weights = tmp_path / "input.safetensors"
    save_safetensors_numpy(
        {"head.w": np.array([1.0, 2.0, 3.0], dtype=np.float32)}, str(raw_weights)
    )
    sealed_dir = tmp_path / "sealed"
    assert (
        cli_main(
            [
                "seal-model",
                "--weights",
                str(raw_weights),
                "--secret-key",
                str(keys_dir / "ci.sk.json"),
                "--arch",
                "CLI-GNN",
                "--dataset-bundle",
                str(bundle_path),
                "--out-dir",
                str(sealed_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "verify-model",
                "--manifest",
                str(sealed_dir / "matseal_mbom.sig.json"),
                "--public-key",
                str(keys_dir / "ci.pk.json"),
                "--expected-dataset-root",
                subset_out["merkle_root"],
            ]
        )
        == 0
    )
    model_out = json.loads(capsys.readouterr().out)
    assert model_out["verified"] is True
    assert model_out["model_arch"] == "CLI-GNN"
    assert model_out["tensor_names"] == ["head.w"]


def test_jarvis_atoms_canonicalization() -> None:
    s = _sample_structure()
    jarvis_frac = {
        "lattice_mat": s.lattice.matrix.tolist(),
        "elements": [site.specie.symbol for site in s.sites],
        "coords": [site.frac_coords.tolist() for site in s.sites],
        "cartesian": False,
    }
    jarvis_cart = {
        "lattice_mat": s.lattice.matrix.tolist(),
        "elements": [site.specie.symbol for site in s.sites],
        "coords": [site.coords.tolist() for site in s.sites],
        "cartesian": True,
    }
    assert canonicalize_structure(jarvis_frac) == canonicalize_structure(s)
    assert canonicalize_structure(jarvis_cart) == canonicalize_structure(s)


def test_matpoison_bench_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records = generate_synthetic_records(40, seed=7)
    inv, attacks, cal_ok = run_poison_bench(records, seed=7, trials=15)
    assert cal_ok is True
    assert len(inv) == 2
    for row in inv:
        assert row.raw_rate == 0.0
        assert row.matseal_rate == 1.0
    assert len(attacks) == 4
    for atk in attacks:
        assert atk.matseal_rate == 1.0
        if atk.attack_id in {"A1", "A2", "A3"}:
            assert atk.baseline_rate == 0.0
        else:
            assert atk.baseline_rate > 0.0  # signed weights-only SHA-256 catches weight byte edits

    out_report = tmp_path / "bench_report.json"
    assert (
        cli_main(
            [
                "bench",
                "--sizes",
                "16",
                "32",
                "--trials",
                "10",
                "--algorithms",
                "ML-DSA-65",
                "--out",
                str(out_report),
            ]
        )
        == 0
    )
    capsys.readouterr()
    parsed = json.loads(out_report.read_text(encoding="utf-8"))
    assert parsed["calibrator_binding_verified"] is True
    assert len(parsed["scale_benchmarks"]) == 2


def test_large_supercell_symmetry_guard() -> None:
    supercell = _sample_structure() * [3, 3, 2]
    assert len(supercell) == 90
    assert _symmetry_number(supercell) == 0
    assert canonicalize_structure(supercell.to(fmt="cif")) == canonicalize_structure(
        supercell.to(fmt="poscar")
    )
    assert canonicalize_structure(supercell) == canonicalize_structure(_sample_structure())


def test_mbom_missing_calibrator_and_key_id_rejection(tmp_path: Path) -> None:
    kp = generate_keypair("ML-DSA-44")
    cal = tmp_path / "calibrator.json"
    cal.write_text(json.dumps({"qhat": 1.5}), encoding="utf-8")

    tensors = {"w": np.array([[1.0, 2.0]], dtype=np.float32)}
    w_path, m_path, _ = seal_tensors(
        tensors,
        out_dir=tmp_path / "out",
        keypair=kp,
        model_arch="GuardNet",
        calibrator_path=cal,
    )

    with pytest.raises(FileNotFoundError, match="calibrator artifact verification"):
        load_verified_tensors(m_path, kp.public_key, calibrator_path=None)

    with pytest.raises(ValueError, match="ML-DSA signature"):
        load_verified_tensors(
            m_path,
            kp.public_key,
            calibrator_path=cal,
            expected_key_id="0000000000000000",
        )

    # Replacing signed weights file with schema-incompatible valid safetensors fails SHA-256
    save_safetensors_numpy({"other": np.array([1.0], dtype=np.float32)}, str(w_path))
    with pytest.raises(ValueError, match="Safetensors weights SHA-256 mismatch"):
        load_verified_tensors(m_path, kp.public_key, calibrator_path=cal)


def test_cli_digest_and_tamper_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys_dir = tmp_path / "keys"
    assert cli_main(["keygen", "--out-dir", str(keys_dir), "--prefix", "neg"]) == 0
    capsys.readouterr()

    rec_file = tmp_path / "single.json"
    rec_file.write_text(
        json.dumps(
            {
                "formula": "O3Fe2",
                "property_type": "band_gap",
                "value": 2100.0,
                "unit": "meV",
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["digest", "--input", str(rec_file)]) == 0
    digest_out = json.loads(capsys.readouterr().out)
    assert digest_out["canonical_record"]["reduced_formula"] == "Fe2O3"
    assert digest_out["canonical_record"]["canonical_value"] == pytest.approx(2.1)

    records_path = tmp_path / "ds.jsonl"
    records_path.write_text(rec_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    bundle_path = tmp_path / "ds.sig.json"
    assert (
        cli_main(
            [
                "sign-dataset",
                "--records",
                str(records_path),
                "--secret-key",
                str(keys_dir / "neg.sk.json"),
                "--out",
                str(bundle_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Tamper a record inside signed bundle -> verify-subset must exit 1
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["records"][0]["record"]["canonical_value"] = 99.0
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    assert (
        cli_main(
            [
                "verify-subset",
                "--bundle",
                str(bundle_path),
                "--public-key",
                str(keys_dir / "neg.pk.json"),
            ]
        )
        == 1
    )
    capsys.readouterr()


def test_saved_reports_match_schemas_and_paper_invariants() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bench_path = repo_root / "reports" / "matpoison_bench_report.json"
    mgv_path = repo_root / "reports" / "matgraphverify_provenance_report.json"

    assert bench_path.exists()
    bench = BenchReport.model_validate_json(bench_path.read_text(encoding="utf-8"))
    assert bench.record_count == 7069
    assert bench.calibrator_binding_verified is True
    assert all(inv.matseal_rate >= 0.99 for inv in bench.representation_invariance)
    assert all(atk.matseal_rate == 1.0 for atk in bench.poison_attacks)

    assert mgv_path.exists()
    mgv = json.loads(mgv_path.read_text(encoding="utf-8"))
    assert len(mgv["sealed_checkpoints"]) == 3
    assert all(c["max_abs_diff"] == 0.0 for c in mgv["sealed_checkpoints"])
    assert mgv["gnn_poison_eval"]["clean_verified"]["coverage"] >= 0.94
    assert mgv["gnn_poison_eval"]["calibrator_qhat_tamper"]["coverage"] < 0.75

    full_path = repo_root / "reports" / "matseal_full_scale_93902.json"
    assert full_path.exists()
    full = json.loads(full_path.read_text(encoding="utf-8"))
    assert full["record_count"] == 93902
    assert full["proof_steps"] == 17
    assert len(full["pqc"]) == 3


def test_torch_like_tensor_duck_typing(tmp_path: Path) -> None:
    class _FakeTorchTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> _FakeTorchTensor:
            return self

        def cpu(self) -> _FakeTorchTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    kp = generate_keypair("ML-DSA-65")
    expected_w = np.array([[0.25, -0.5], [1.25, 0.75]], dtype=np.float32)
    _, manifest_path, _ = seal_tensors(
        {"convs.0.weight": _FakeTorchTensor(expected_w)},
        out_dir=tmp_path / "torch_sealed",
        keypair=kp,
        model_arch="CrystalPlausibilityGNN",
    )
    _, loaded = load_verified_tensors(manifest_path, kp.public_key)
    np.testing.assert_allclose(loaded["convs.0.weight"], expected_w)


def test_merkle_proof_position_is_bound_to_index_and_tree_size() -> None:
    for size in range(1, 34):
        leaves = [f"{i:064x}" for i in range(size)]
        tree = build_merkle_tree(leaves)
        for idx, leaf in enumerate(leaves):
            proof = generate_proof(tree, idx, leaf)
            assert verify_proof(proof, tree.root_hex, expected_tree_size=size)
            assert not verify_proof(proof, tree.root_hex, expected_tree_size=size + 1)
            for wrong in range(-1, size + 2):
                if wrong != idx:
                    moved = proof.model_copy(update={"leaf_index": wrong})
                    assert not verify_proof(moved, tree.root_hex, expected_tree_size=size)


@pytest.mark.parametrize(
    "tamper", ["none", "entry_index", "both_indices", "tree_size", "duplicate"]
)
def test_verify_subset_rejects_forged_positions_and_duplicates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tamper: str
) -> None:
    assert cli_main(["keygen", "--out-dir", str(tmp_path), "--prefix", "k"]) == 0
    records = tmp_path / "records.json"
    records.write_text(
        json.dumps(
            [
                {"formula": f, "property_type": "band_gap", "value": v, "unit": "eV"}
                for f, v in [("Fe2O3", 2.1), ("GaAs", 1.42), ("SiC", 2.36)]
            ]
        ),
        encoding="utf-8",
    )
    path = tmp_path / "bundle.json"
    sign_args = ["--records", str(records), "--secret-key", str(tmp_path / "k.sk.json")]
    assert cli_main(["sign-dataset", *sign_args, "--out", str(path)]) == 0

    bundle = json.loads(path.read_text(encoding="utf-8"))
    entry = bundle["records"][0]
    if tamper in {"entry_index", "both_indices"}:
        entry["leaf_index"] = 1
    if tamper == "both_indices":
        entry["proof"]["leaf_index"] = 1
    if tamper == "tree_size":
        entry["proof"]["tree_size"] = 4
    if tamper == "duplicate":
        bundle["records"].append(entry)
    path.write_text(json.dumps(bundle), encoding="utf-8")

    verify_args = ["--bundle", str(path), "--public-key", str(tmp_path / "k.pk.json")]
    assert cli_main(["verify-subset", *verify_args]) == (0 if tamper == "none" else 1)
    capsys.readouterr()


@pytest.mark.parametrize("backend", ["pqcrypto", "mldsa"])
def test_envelope_header_is_signed(backend: str) -> None:
    kp = generate_keypair("ML-DSA-65")
    env = sign_envelope({"merkle_root": "ab" * 32}, kp)
    assert verify_envelope(env, kp.public_key, backend=backend)
    assert env.authenticated_signed_at == env.signed_at
    for change in (
        {"signed_at": "1999-01-01T00:00:00+00:00"},
        {"envelope_version": ENVELOPE_V1},
        {"envelope_version": "matseal-envelope-v99"},
    ):
        assert not verify_envelope(env.model_copy(update=change), kp.public_key, backend=backend)


def test_legacy_v1_envelope_verifies_without_authenticated_date() -> None:
    kp = generate_keypair("ML-DSA-65")
    env = sign_envelope({"count": 3}, kp)
    legacy_sig = _PQCRYPTO_MAP[kp.algorithm].sign(kp.secret_key, _DOMAIN_TAG_V1 + b'{"count":3}')
    legacy = env.model_copy(
        update={
            "envelope_version": ENVELOPE_V1,
            "signature_b64": __import__("base64").b64encode(legacy_sig).decode("ascii"),
        }
    )
    assert verify_envelope(legacy, kp.public_key)
    assert legacy.authenticated_signed_at is None


def test_subset_export_does_not_expose_guessable_sibling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hidden = {"formula": "GaAs", "property_type": "band_gap", "value": 1.42, "unit": "eV"}
    shown = {"formula": "Fe2O3", "property_type": "band_gap", "value": 2.1, "unit": "eV"}
    records = tmp_path / "records.json"
    records.write_text(json.dumps([shown, hidden]), encoding="utf-8")
    full, subset = tmp_path / "full.json", tmp_path / "subset.json"
    secret, public = tmp_path / "k.sk.json", tmp_path / "k.pk.json"
    assert cli_main(["keygen", "--out-dir", str(tmp_path), "--prefix", "k"]) == 0
    sign_args = ["--records", str(records), "--secret-key", str(secret), "--out", str(full)]
    assert cli_main(["sign-dataset", *sign_args]) == 0
    export_args = ["--bundle", str(full), "--formula", "Fe2O3", "--out", str(subset)]
    assert cli_main(["export-subset", *export_args]) == 0

    hidden_entry = json.loads(full.read_text(encoding="utf-8"))["records"][1]
    text = subset.read_text(encoding="utf-8")
    assert hidden_entry["salt"] not in text
    assert hidden_entry["leaf_digest"] not in text

    # A correct guess of the hidden record must not match the sibling hash in the proof.
    bundle = json.loads(text)
    sibling = bundle["records"][0]["proof"]["steps"][0]["sibling_hex"]
    guess = bytes.fromhex(canonical_digest(hidden))
    assert hashlib.sha256(b"\x00" + guess).hexdigest() != sibling

    verify_args = ["verify-subset", "--bundle", str(subset), "--public-key", str(public)]
    assert cli_main(verify_args) == 0
    for salt in (None, "00" * 32, "00"):
        bundle["records"][0]["salt"] = salt
        subset.write_text(json.dumps(bundle), encoding="utf-8")
        assert cli_main(verify_args) == 1
    capsys.readouterr()


def test_salted_leaf_digest_requires_full_length_inputs() -> None:
    digest = "ab" * 32
    assert salted_leaf_digest(digest, "01" * 32) != salted_leaf_digest(digest, "02" * 32)
    with pytest.raises(ValueError, match="32 bytes"):
        salted_leaf_digest(digest, "01")


def test_lattice_angles_stay_paired_with_axes() -> None:
    cells = [
        Structure(Lattice.from_parameters(4, 5, 6, *angles), ["Po"], [[0, 0, 0]])
        for angles in permutations((76, 81, 87))
    ]
    assert len({canonicalize_structure(c) for c in cells}) == 6
    assert len({canonicalize_structure(c, schema=STRUCT_V4) for c in cells}) == 1  # legacy bug

    # Relabelling the axes of one lattice describes the same crystal.
    m = cells[0].lattice.matrix
    for order in permutations(range(3)):
        relabelled = Structure(Lattice(m[list(order)]), ["Po"], [[0, 0, 0]])
        assert canonicalize_structure(relabelled) == canonicalize_structure(cells[0])


def test_legacy_digests_are_unchanged_from_0_2_2() -> None:
    struct = _sample_structure()
    record = {
        "formula": "Fe2O3",
        "property_type": "band_gap",
        "value": 2.1,
        "unit": "eV",
        "structure": struct.as_dict(),
    }
    legacy = canonicalize_record(record, structure_schema=STRUCT_V4)
    assert (
        legacy.structure_digest
        == "a16995d630e8ee87285028a4b33b8468f43b1484be1da886c79199056800eee4"
    )
    assert (
        canonical_digest(legacy)
        == "b85c35b30b9f4fe2735c2058e4254110645b93b7b890e0cb67758ebb2033b797"
    )
    assert canonical_digest(record) != canonical_digest(legacy)
    with pytest.raises(ValueError, match="cannot carry structure_schema"):
        canonical_digest(legacy.model_copy(update={"structure_schema": "forged"}))
