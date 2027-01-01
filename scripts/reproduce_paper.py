"""Reproduce all empirical audits, benchmarks, and GNN sealing results for the MatSeal paper."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifParser

from matseal.bench import (
    load_jarvis_records,
    run_benchmark_suite,
    run_scale_bench,
)
from matseal.canonical import (
    STRUCT_V4,
    _symmetry_number,
    _to_primitive_niggli,
    canonicalize_structure,
    parse_structure_input,
)
from matseal.pqc import generate_keypair
from matseal.weights import load_verified_tensors, seal_tensors


def _quant(value: float, decimals: int) -> float:
    rounded = round(float(value), decimals)
    return 0.0 if rounded == 0.0 else rounded


def _row_to_structure(row: dict[str, Any]) -> Structure:
    atoms = row["atoms"]
    return Structure(
        lattice=atoms["lattice_mat"],
        species=atoms["elements"],
        coords=atoms["coords"],
        coords_are_cartesian=bool(atoms.get("cartesian", False)),
    )


def _hash_v1_niggli_fractional(struct: Structure) -> str:
    """Baseline v1: Niggli-reduced cell with sorted fractional coordinates (non-primitive)."""
    reduced = struct.get_reduced_structure()
    lat = reduced.lattice
    sites = sorted(
        (site.specie.symbol, *[_quant(c % 1.0, 4) for c in site.frac_coords])
        for site in reduced.sites
    )
    payload = {
        "schema": "v1-niggli-frac",
        "lengths": [_quant(x, 3) for x in lat.abc],
        "angles": [_quant(x, 1) for x in lat.angles],
        "sites": sites,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _hash_v2_distance(struct: Structure, *, decimals: int = 2) -> str:
    """Baseline v2: Non-primitive Niggli cell with sorted pairwise distances (no chirality)."""
    reduced = struct.get_reduced_structure()
    lat = reduced.lattice
    dmat = reduced.distance_matrix
    species = [site.specie.symbol for site in reduced.sites]
    n_sites = len(reduced)
    pairs = sorted(
        (*sorted((species[i], species[j])), _quant(float(dmat[i, j]), decimals))
        for i in range(n_sites)
        for j in range(i + 1, n_sites)
    )
    payload = {
        "schema": f"v2-dist-{decimals}",
        "formula": reduced.composition.reduced_formula,
        "num_sites": n_sites,
        "lengths": [_quant(x, decimals) for x in sorted(lat.abc)],
        "angles": [_quant(x, 1) for x in sorted(lat.angles)],
        "volume": _quant(lat.volume, 1),
        "pairs": pairs,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _hash_v3_spglib32(struct: Structure) -> str:
    """Baseline v3: Non-primitive Niggli cell, 0.001 A distances + spglib <=32 sites."""
    reduced = struct.get_reduced_structure()
    lat = reduced.lattice
    dmat = reduced.distance_matrix
    species = [site.specie.symbol for site in reduced.sites]
    n_sites = len(reduced)
    pairs = sorted(
        (*sorted((species[i], species[j])), _quant(float(dmat[i, j]), 3))
        for i in range(n_sites)
        for j in range(i + 1, n_sites)
    )
    payload = {
        "schema": "v3-spglib32",
        "formula": reduced.composition.reduced_formula,
        "num_sites": n_sites,
        "spg_number": _symmetry_number(reduced, max_sites=32),
        "lengths": [_quant(x, 3) for x in sorted(lat.abc)],
        "angles": [_quant(x, 1) for x in sorted(lat.angles)],
        "volume": _quant(lat.volume, 1),
        "pairs": pairs,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _chiral_pair_checks(hash_fn: Any) -> dict[str, bool]:
    """Evaluate mirror separation, achiral symmetry, and conventional/supercell invariance."""
    # P2_1 (#4) chiral pair
    s_p21_r = Structure.from_spacegroup(
        4,
        Lattice.monoclinic(5.1, 6.2, 7.3, 98.0),
        ["Si", "O", "C"],
        [[0.11, 0.23, 0.37], [0.42, 0.61, 0.19], [0.78, 0.15, 0.64]],
    )
    s_p21_l = Structure(
        s_p21_r.lattice, s_p21_r.species, [[-c for c in f] for f in s_p21_r.frac_coords]
    )

    # P2_1 2_1 2_1 (#19) chiral pair
    s_p212121_r = Structure.from_spacegroup(
        19,
        Lattice.orthorhombic(5.2, 6.7, 8.1),
        ["Al", "P", "O"],
        [[0.12, 0.29, 0.41], [0.53, 0.17, 0.72], [0.31, 0.64, 0.13]],
    )
    s_p212121_l = Structure(
        s_p212121_r.lattice,
        s_p212121_r.species,
        [[-c for c in f] for f in s_p212121_r.frac_coords],
    )

    # Quartz P3_1 2 1 (#152) vs P3_2 2 1 (#154)
    lat_h = Lattice.hexagonal(4.91, 5.40)
    sites = [[0.47, 0.0, 0.0], [0.41, 0.27, 0.12]]
    q_r = Structure.from_spacegroup("P3_121", lat_h, ["Si", "O"], sites)
    q_l = Structure.from_spacegroup(
        "P3_221", lat_h, ["Si", "O"], [[0.47, 0.0, 0.0], [0.41, 0.27, 0.88]]
    )

    # Distorted >64-atom chiral cell (96-site 2x2x2 quartz with 1 displaced atom)
    q_dist_r = (q_r * [2, 2, 2]).copy()
    q_dist_r.translate_sites([0], [0.02, 0.01, -0.015], frac_coords=True)
    q_dist_l = Structure(
        q_dist_r.lattice, q_dist_r.species, [[-c for c in f] for f in q_dist_r.frac_coords]
    )

    # Conventional FCC vs primitive FCC
    fcc_conv = Structure(
        Lattice.cubic(4.08),
        ["Au", "Au", "Au", "Au"],
        [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )
    fcc_prim = fcc_conv.get_primitive_structure()

    # Exact 2x2x2 supercell of quartz
    q_super = q_r * [2, 2, 2]

    # Achiral centrosymmetric control (mirror must match)
    achiral = Structure(
        Lattice.cubic(4.2),
        ["Fe", "Fe", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
    )
    achiral_m = Structure(
        achiral.lattice, achiral.species, [[-c for c in f] for f in achiral.frac_coords]
    )

    # Triclinic cells that differ only in which angle lies between which axes
    tri_a, tri_b = (
        Structure(Lattice.from_parameters(4, 5, 6, *angles), ["Po"], [[0, 0, 0]])
        for angles in ((76, 81, 87), (87, 81, 76))
    )

    return {
        "angle_axis_pairing_separated": hash_fn(tri_a) != hash_fn(tri_b),
        "p21_mirror_separated": hash_fn(s_p21_r) != hash_fn(s_p21_l),
        "p212121_mirror_separated": hash_fn(s_p212121_r) != hash_fn(s_p212121_l),
        "quartz_p3121_p3221_separated": hash_fn(q_r) != hash_fn(q_l),
        "chiral_gt64_supercell_mirror_separated": hash_fn(q_dist_r) != hash_fn(q_dist_l),
        "conventional_vs_primitive_fcc_equal": hash_fn(fcc_conv) == hash_fn(fcc_prim),
        "quartz_2x2x2_supercell_equal": hash_fn(q_super) == hash_fn(q_r),
        "achiral_mirror_equal": hash_fn(achiral) == hash_fn(achiral_m),
    }


def _audit_corpus_chunk(
    chunk: list[dict[str, Any]],
) -> tuple[
    list[tuple[str, str, int, dict[str, str], dict[str, float]]],
    dict[str, float],
    dict[str, int],
]:
    audit_schemes = {
        "v2_dist_001A": lambda s: _hash_v2_distance(s, decimals=2),
        "v3_dist_0001A_spglib32": _hash_v3_spglib32,
        "v4_prim_se3_0001A": lambda s: canonicalize_structure(s, decimals=3, schema=STRUCT_V4),
        "v5_prim_se3_0001A": lambda s: canonicalize_structure(s, decimals=3),
        "v4_prim_se3_001A": lambda s: canonicalize_structure(s, decimals=2, schema=STRUCT_V4),
        "v5_prim_se3_001A": lambda s: canonicalize_structure(s, decimals=2),
    }
    rows_out: list[tuple[str, str, int, dict[str, str], dict[str, float]]] = []
    timings: dict[str, float] = dict.fromkeys(audit_schemes, 0.0)
    errors: dict[str, int] = dict.fromkeys(audit_schemes, 0)

    for row in chunk:
        s = _row_to_structure(row)
        red = _to_primitive_niggli(s)
        spg = _symmetry_number(red)
        digests: dict[str, str] = {}
        row_times: dict[str, float] = {}
        for name, fn in audit_schemes.items():
            t_start = time.perf_counter()
            try:
                digests[name] = fn(s)
            except Exception:
                errors[name] += 1
            dt = time.perf_counter() - t_start
            timings[name] += dt
            row_times[name] = dt
        rows_out.append((str(row["jid"]), red.composition.reduced_formula, spg, digests, row_times))
    return rows_out, timings, errors


def run_canonical_audit(
    jarvis_zip: Path,
    *,
    invariance_trials: int = 1000,
    run_full_corpus: bool = True,
) -> dict[str, Any]:
    """Reproduce Table 1: format invariance, supercells, chiral tests, and full JARVIS audit."""
    with zipfile.ZipFile(jarvis_zip) as zf:
        rows = json.loads(zf.read(zf.namelist()[0]))

    schemes = {
        "v1_niggli_frac": _hash_v1_niggli_fractional,
        "v2_dist_001A": lambda s: _hash_v2_distance(s, decimals=2),
        "v3_dist_0001A_spglib32": _hash_v3_spglib32,
        "v4_prim_se3_0001A": lambda s: canonicalize_structure(s, decimals=3, schema=STRUCT_V4),
        "v5_prim_se3_0001A": lambda s: canonicalize_structure(s, decimals=3),
        "v4_prim_se3_001A": lambda s: canonicalize_structure(s, decimals=2, schema=STRUCT_V4),
        "v5_prim_se3_001A": lambda s: canonicalize_structure(s, decimals=2),
    }

    invariance_summary: dict[str, Any] = {}
    sample_rows = rows[:invariance_trials]

    # Pre-build parsed structures & CIF/POSCAR/supercell variants once per crystal
    parsed_triples: list[tuple[Structure, Structure, Structure, Structure | None]] = []
    for row in sample_rows:
        s0 = _row_to_structure(row)
        s_cif = CifParser.from_str(s0.to(fmt="cif"), frac_tolerance=0.0).parse_structures(
            primitive=False
        )[0]
        s_pos = Structure.from_str(s0.to(fmt="poscar"), fmt="poscar")
        s_sup = s0 * [2, 1, 1] if len(s0) <= 20 else None
        parsed_triples.append((s0, s_cif, s_pos, s_sup))

    for name, fn in schemes.items():
        t0 = time.perf_counter()
        cif_ok = 0
        sup_total = 0
        sup_ok = 0
        for s0, s_cif, s_pos, s_sup in parsed_triples:
            d0 = fn(s0)
            if d0 == fn(s_cif) == fn(s_pos):
                cif_ok += 1
            if s_sup is not None:
                sup_total += 1
                if fn(s_sup) == d0:
                    sup_ok += 1
        elapsed = time.perf_counter() - t0
        invariance_summary[name] = {
            "cif_poscar_trials": len(parsed_triples),
            "cif_poscar_preserved": cif_ok,
            "cif_poscar_rate": round(cif_ok / len(parsed_triples), 4),
            "supercell_trials": sup_total,
            "supercell_preserved": sup_ok,
            "supercell_rate": round(sup_ok / sup_total, 4) if sup_total else None,
            "elapsed_s": round(elapsed, 2),
            "constructed_checks": _chiral_pair_checks(fn),
        }

    corpus_audit: dict[str, Any] = {}
    if run_full_corpus:
        audit_names = (
            "v2_dist_001A",
            "v3_dist_0001A_spglib32",
            "v4_prim_se3_0001A",
            "v4_prim_se3_001A",
            "v5_prim_se3_0001A",
            "v5_prim_se3_001A",
        )
        buckets: dict[str, dict[str, list[tuple[str, str, int]]]] = {
            k: defaultdict(list) for k in audit_names
        }
        timings: dict[str, float] = dict.fromkeys(audit_names, 0.0)
        errors: dict[str, int] = dict.fromkeys(audit_names, 0)

        workers = min(8, os.cpu_count() or 1)
        chunk_size = max(500, (len(rows) + workers - 1) // workers)
        chunks = [rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)]

        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rows_out, chunk_timings, chunk_errors in pool.map(_audit_corpus_chunk, chunks):
                for jid, formula, spg, digests, _ in rows_out:
                    meta = (jid, formula, spg)
                    for name, digest in digests.items():
                        buckets[name][digest].append(meta)
                for name in audit_names:
                    timings[name] += chunk_timings[name]
                    errors[name] += chunk_errors[name]

        for name in audit_names:
            colliding = {h: vals for h, vals in buckets[name].items() if len(vals) > 1}
            diff_spg = {h: vals for h, vals in colliding.items() if len({x[2] for x in vals}) > 1}
            same_spg = {h: vals for h, vals in colliding.items() if len({x[2] for x in vals}) == 1}
            corpus_audit[name] = {
                "total_crystals": len(rows),
                "errors": errors[name],
                "unique_digests": len(buckets[name]),
                "colliding_buckets_total": len(colliding),
                "cross_spacegroup_collisions": len(diff_spg),
                "same_spacegroup_collisions": len(same_spg),
                "cpu_time_s": round(timings[name], 2),
                "cpu_ms_per_crystal": round(timings[name] * 1000.0 / len(rows), 4),
            }

    return {
        "dataset": jarvis_zip.name,
        "invariance_and_chiral_ablations": invariance_summary,
        "full_corpus_collision_audit": corpus_audit,
    }


def run_gnn_sealing_and_conformal_eval(
    *,
    jarvis_zip: Path,
    mgv_artifacts_dir: Path,
    calibrator_path: Path,
) -> dict[str, Any]:
    """Reproduce Table 3 using MatGraphVerify CrystalPlausibilityGNN checkpoints and JARVIS."""
    import sys

    import torch

    mgv_src = mgv_artifacts_dir.parent / "src"
    if str(mgv_src) not in sys.path:
        sys.path.insert(0, str(mgv_src))

    from matgraphverify.gnn import CrystalPlausibilityGNN
    from matgraphverify.graph import structure_to_graph
    from matgraphverify.schemas import PropertyType
    from matgraphverify.train import _predict_batch

    kp = generate_keypair("ML-DSA-65")
    sealed_results = []
    loaded_model = None

    with zipfile.ZipFile(jarvis_zip):
        pass  # Validate archive exists early

    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        for ckpt_dir_name in ("checkpoint", "checkpoint_seed7", "checkpoint_seed13"):
            ckpt_dir = mgv_artifacts_dir / ckpt_dir_name
            pt_path = ckpt_dir / "model_weights.pt"
            cal_json = ckpt_dir / "calibrator.json"
            if not pt_path.exists():
                continue

            raw_sd = torch.load(pt_path, map_location="cpu", weights_only=True)
            state_dict = (
                raw_sd["state_dict"]
                if isinstance(raw_sd, dict) and "state_dict" in raw_sd
                else raw_sd
            )
            hidden_dim = int(state_dict["node_embed.2.weight"].shape[0])
            num_layers = sum(
                1 for k in state_dict if k.startswith("convs.") and k.endswith(".norm.weight")
            )
            model = CrystalPlausibilityGNN(hidden_dim=hidden_dim, num_layers=num_layers)
            model.load_state_dict(state_dict)

            t0 = time.perf_counter()
            w_path, m_path, _ = seal_tensors(
                state_dict,
                out_dir=tmpdir / ckpt_dir_name,
                keypair=kp,
                model_arch="CrystalPlausibilityGNN",
                dataset_record_count=93902,
                calibrator_path=cal_json if cal_json.exists() else calibrator_path,
            )
            seal_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            _, verified_tensors = load_verified_tensors(
                m_path,
                kp.public_key,
                calibrator_path=cal_json if cal_json.exists() else calibrator_path,
                expected_key_id=kp.key_id,
                backend="pqcrypto",
            )
            ver_pq_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            load_verified_tensors(
                m_path,
                kp.public_key,
                calibrator_path=cal_json if cal_json.exists() else calibrator_path,
                expected_key_id=kp.key_id,
                backend="mldsa",
            )
            ver_py_ms = (time.perf_counter() - t0) * 1000.0

            max_diff = max(
                float(np.max(np.abs(state_dict[k].detach().cpu().numpy() - verified_tensors[k])))
                for k in verified_tensors
            )
            sealed_results.append(
                {
                    "name": ckpt_dir_name,
                    "pt_bytes": pt_path.stat().st_size,
                    "safetensors_bytes": w_path.stat().st_size,
                    "mbom_sig_bytes": m_path.stat().st_size,
                    "tensor_count": len(verified_tensors),
                    "max_abs_diff": max_diff,
                    "seal_ms": round(seal_ms, 2),
                    "verify_pqcrypto_ms": round(ver_pq_ms, 2),
                    "verify_mldsa_ms": round(ver_py_ms, 2),
                }
            )
            if ckpt_dir_name == "checkpoint":
                loaded_model = model

    if loaded_model is None:
        raise FileNotFoundError(f"No MatGraphVerify checkpoints found in {mgv_artifacts_dir}")

    # Evaluate split-conformal poisoning across 500 calibration + 500 test JARVIS crystals
    jarvis_recs = load_jarvis_records(jarvis_zip, limit=1000)
    graphs = [structure_to_graph(parse_structure_input(rec["atoms"])) for rec in jarvis_recs]
    targets_arr = np.array([float(rec["value"]) for rec in jarvis_recs])

    device = torch.device("cpu")
    clean_out = _predict_batch(loaded_model, graphs, device)
    preds_arr, raw_sig_arr = clean_out[PropertyType.BAND_GAP]
    sigmas_arr = np.maximum(raw_sig_arr, 1e-4)

    cal_p, test_p = preds_arr[:500], preds_arr[500:]
    cal_y, test_y = targets_arr[:500], targets_arr[500:]
    cal_s, test_s = sigmas_arr[:500], sigmas_arr[500:]

    clean_scores = np.abs(cal_y - cal_p) / cal_s
    q_clean = float(np.quantile(clean_scores, 0.95))

    rng = np.random.default_rng(42)
    spoof_y = cal_y.copy()
    nonzero_cal = np.where(cal_y > 0.05)[0]
    spoof_idx = rng.choice(nonzero_cal, size=min(50, len(nonzero_cal)), replace=False)
    spoof_y[spoof_idx] *= 1000.0
    q_spoof = float(np.quantile(np.abs(spoof_y - cal_p) / cal_s, 0.95))

    q_tamper = q_clean * 0.25

    sd = loaded_model.state_dict()
    backup = {k: v.clone() for k, v in sd.items()}
    for k in sd:
        if "heads." in k:
            sd[k] = sd[k] * 0.65
    loaded_model.load_state_dict(sd)
    corr_out = _predict_batch(loaded_model, graphs[500:], device)
    loaded_model.load_state_dict(backup)
    corr_p, corr_raw_s = corr_out[PropertyType.BAND_GAP]
    corr_s = np.maximum(corr_raw_s, 1e-4)

    def _eval(p: np.ndarray, s: np.ndarray, y: np.ndarray, q: float) -> dict[str, float]:
        half = q * s
        cov = float(np.mean(np.abs(y - p) <= half))
        return {
            "mae_eV": round(float(np.mean(np.abs(y - p))), 4),
            "coverage": round(cov, 4),
            "mean_width_eV": round(float(np.mean(2.0 * half)), 4),
            "q_hat": round(q, 4),
        }

    return {
        "sealed_checkpoints": sealed_results,
        "gnn_poison_eval": {
            "n_cal": 500,
            "n_test": 500,
            "clean_verified": _eval(test_p, test_s, test_y, q_clean),
            "unit_spoof_10pct_calibration": _eval(test_p, test_s, test_y, q_spoof),
            "calibrator_qhat_tamper": _eval(test_p, test_s, test_y, q_tamper),
            "weight_scale_corruption_35pct": _eval(corr_p, corr_s, test_y, q_clean),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce MatSeal paper tables and reports.")
    parser.add_argument(
        "--jarvis-zip",
        type=Path,
        default=Path("../matgraphverify/data/raw/jdft_3d-9-24-2025.json.zip"),
    )
    parser.add_argument(
        "--foundry-zip",
        type=Path,
        default=Path("../matgraphverify/data/raw/foundry_ml_exp_bandgaps.json.zip"),
    )
    parser.add_argument(
        "--mgv-artifacts",
        type=Path,
        default=Path("../matgraphverify/artifacts"),
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--cif-trials", type=int, default=1000)
    parser.add_argument("--skip-full-corpus", action="store_true")
    parser.add_argument("--skip-gnn", action="store_true")
    args = parser.parse_args()

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    cal_path = args.mgv_artifacts / "checkpoint" / "calibrator.json"

    # 1. Table 2: MatPoisonBench
    bench_report = run_benchmark_suite(
        jarvis_zip=args.jarvis_zip if args.jarvis_zip.exists() else None,
        foundry_zip=args.foundry_zip if args.foundry_zip.exists() else None,
        calibrator_path=cal_path if cal_path.exists() else None,
        jarvis_limit=5000,
        sizes=(100, 500, 5000),
        trials=100,
    )
    (args.reports_dir / "matpoison_bench_report.json").write_text(
        bench_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote reports/matpoison_bench_report.json")

    if args.jarvis_zip.exists():
        # 2. Table 1: Canonicalization Ablations + 93,902-Crystal Collision Audit
        audit = run_canonical_audit(
            args.jarvis_zip,
            invariance_trials=args.cif_trials,
            run_full_corpus=not args.skip_full_corpus,
        )
        (args.reports_dir / "matseal_canonical_audit_report.json").write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
        print("Wrote reports/matseal_canonical_audit_report.json")

        # 3. Full 93,902-Crystal Merkle + PQC Scale Report
        if not args.skip_full_corpus:
            all_jarvis = load_jarvis_records(args.jarvis_zip, limit=100000)
            scale_93k = run_scale_bench(all_jarvis, sizes=(len(all_jarvis),))
            full_scale = {
                "dataset": f"JARVIS-DFT-3D full archive ({args.jarvis_zip.name})",
                "record_count": len(all_jarvis),
                "canonicalize_ms": scale_93k[0].canonicalize_ms,
                "merkle_build_ms": scale_93k[0].merkle_build_ms,
                "single_proof_ms": scale_93k[0].single_proof_ms,
                "proof_steps": scale_93k[0].proof_steps,
                "proof_json_bytes": scale_93k[0].proof_json_bytes,
                "pqc": [
                    {
                        "algorithm": pt.algorithm,
                        "sign_ms": pt.sign_ms,
                        "verify_pqcrypto_ms": pt.verify_pqcrypto_ms,
                        "verify_mldsa_ms": pt.verify_mldsa_ms,
                        "envelope_json_bytes": pt.envelope_json_bytes,
                    }
                    for pt in scale_93k
                ],
            }
            (args.reports_dir / "matseal_full_scale_93902.json").write_text(
                json.dumps(full_scale, indent=2) + "\n", encoding="utf-8"
            )
            print("Wrote reports/matseal_full_scale_93902.json")

    has_mgv = (args.mgv_artifacts / "checkpoint").exists()
    if not args.skip_gnn and args.jarvis_zip.exists() and has_mgv:
        mgv_report = run_gnn_sealing_and_conformal_eval(
            jarvis_zip=args.jarvis_zip,
            mgv_artifacts_dir=args.mgv_artifacts,
            calibrator_path=cal_path,
        )
        (args.reports_dir / "matgraphverify_provenance_report.json").write_text(
            json.dumps(mgv_report, indent=2) + "\n", encoding="utf-8"
        )
        print("Wrote reports/matgraphverify_provenance_report.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
