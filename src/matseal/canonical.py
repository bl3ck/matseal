"""Symmetry- and unit-invariant canonical digests for crystal structures and material claims."""

from __future__ import annotations

import contextlib
import hashlib
import json
from typing import Any

import numpy as np
import pint
import spglib
import spglib.error
from pydantic import BaseModel, Field
from pymatgen.core import Composition, Element, Structure
from pymatgen.io.cif import CifParser

UREG = pint.UnitRegistry()
UREG.define("atom = [entity]")

STRUCT_V4 = "matseal-struct-v4"
STRUCT_V5 = "matseal-struct-v5"
RECORD_V1 = "matseal-canonical-v1"
RECORD_V2 = "matseal-canonical-v2"

# The 65 Sohncke space groups that permit chiral (mirror-distinct) crystal structures.
SOHNCKE_SPACEGROUPS: frozenset[int] = frozenset(
    {
        1,
        3,
        4,
        5,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        75,
        76,
        77,
        78,
        79,
        80,
        89,
        90,
        91,
        92,
        93,
        94,
        95,
        96,
        97,
        98,
        143,
        144,
        145,
        146,
        149,
        150,
        151,
        152,
        153,
        154,
        155,
        168,
        169,
        170,
        171,
        172,
        173,
        177,
        178,
        179,
        180,
        181,
        182,
        195,
        196,
        197,
        198,
        199,
        207,
        208,
        209,
        210,
        211,
        212,
        213,
        214,
    }
)

_PERIODIC_SHIFTS = np.array(
    [(i, j, k) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2) for k in (-2, -1, 0, 1, 2)],
    dtype=float,
)

CANONICAL_UNITS: dict[str, str] = {
    "band_gap": "eV",
    "formation_energy": "eV / atom",
    "bulk_modulus": "GPa",
    "density": "g / cm ** 3",
}


class CanonicalMaterialRecord(BaseModel):
    """Canonicalized materials claim whose SHA-256 digest is format- and unit-invariant."""

    schema_version: str = Field(default=RECORD_V2)
    reduced_formula: str
    property_type: str
    canonical_value: float
    canonical_unit: str
    method_fidelity: str = Field(default="unspecified")
    functional: str = Field(default="")
    structure_digest: str | None = Field(default=None)
    structure_schema: str | None = Field(default=None)
    source_id: str = Field(default="")


def _quantize(value: float, decimals: int = 6) -> float:
    rounded = round(float(value), decimals)
    return 0.0 if rounded == 0.0 else rounded


def normalize_quantity(property_type: str, value: float, unit: str) -> tuple[float, str]:
    """Convert ``(value, unit)`` into canonical SI units for supported physical properties."""
    target_unit = CANONICAL_UNITS.get(property_type)
    if target_unit is None:
        return _quantize(value, 6), unit.strip()

    cleaned = unit.strip().replace("^", "**")
    qty = UREG.Quantity(float(value), cleaned).to(target_unit)
    canonical_label = target_unit.replace(" / ", "/").replace(" ** ", "^")
    return _quantize(qty.magnitude, 6), canonical_label


def _structure_from_mapping(raw: dict[str, Any]) -> Structure:
    if "lattice_mat" in raw and "elements" in raw and "coords" in raw:
        return Structure(
            lattice=raw["lattice_mat"],
            species=raw["elements"],
            coords=raw["coords"],
            coords_are_cartesian=bool(raw.get("cartesian", False)),
        )
    return Structure.from_dict(raw)


def parse_structure_input(structure_input: dict[str, Any] | str | Structure) -> Structure:
    """Parse a pymatgen Structure, dict, JARVIS atoms dict, CIF string, or POSCAR string."""
    if isinstance(structure_input, Structure):
        return structure_input
    if isinstance(structure_input, dict):
        return _structure_from_mapping(structure_input)
    if isinstance(structure_input, str):
        text = structure_input.strip()
        if text.startswith("{"):
            return _structure_from_mapping(json.loads(text))
        if "data_" in text or "_cell_length_a" in text:
            return CifParser.from_str(text, frac_tolerance=0.0).parse_structures(primitive=False)[0]
        return Structure.from_str(text, fmt="poscar")
    raise TypeError(f"Unsupported structure input type: {type(structure_input)!r}")


def _to_primitive_niggli(struct: Structure, *, symprec: float = 1e-4) -> Structure:
    """Reduce to a crystallographic primitive cell (tight Angstrom symprec) then Niggli-reduce."""
    with contextlib.suppress(AttributeError):
        spglib.error.OLD_ERROR_HANDLING = False
    try:
        prim_tuple = spglib.find_primitive(
            (
                struct.lattice.matrix,
                struct.frac_coords,
                [site.specie.Z for site in struct.sites],
            ),
            symprec=symprec,
        )
    except Exception:
        prim_tuple = None

    if prim_tuple is not None:
        lattice_mat, frac_coords, numbers = prim_tuple
        prim = Structure(lattice_mat, [Element.from_Z(int(z)) for z in numbers], frac_coords)
    else:
        prim = struct
    return prim.get_reduced_structure()


def _symmetry_number(struct: Structure, *, max_sites: int = 64, symprec: float = 1e-3) -> int:
    if len(struct) > max_sites:
        return 0
    with contextlib.suppress(AttributeError):
        spglib.error.OLD_ERROR_HANDLING = False
    try:
        dataset = spglib.get_symmetry_dataset(
            (
                struct.lattice.matrix,
                struct.frac_coords,
                [site.specie.Z for site in struct.sites],
            ),
            symprec=symprec,
        )
    except Exception:
        return 0
    return int(dataset.number) if dataset is not None else 0


def _chiral_rank_lt(
    ka: tuple[float, str, tuple[float, ...]],
    kb: tuple[float, str, tuple[float, ...]],
    *,
    eps: float = 1e-2,
) -> bool:
    """Compare local neighbor descriptors strictly only when separated well beyond float noise."""
    da, spa, oda = ka
    db, spb, odb = kb
    if spa != spb:
        return spa < spb
    if abs(da - db) > eps:
        return da < db
    for xa, xb in zip(oda, odb, strict=False):
        if abs(xa - xb) > eps:
            return xa < xb
    return False


def _chiral_signature(struct: Structure) -> list[list[Any]]:
    """Compute an SE(3)-invariant, reflection-sensitive local handedness multiset."""
    lat = struct.lattice.matrix
    species = [site.specie.symbol for site in struct.sites]
    n_sites = len(struct)
    shift_cart = _PERIODIC_SHIFTS @ lat
    cart = struct.cart_coords

    sigs: list[tuple[Any, ...]] = []
    for i in range(n_sites):
        vecs = (cart[:, None, :] - cart[i][None, None, :]) + shift_cart[None, :, :]
        dists = np.linalg.norm(vecs, axis=2)
        j_idx, s_idx = np.where(dists > 1e-4)
        d_vals = dists[j_idx, s_idx]
        if len(d_vals) < 3:
            continue
        order = np.argsort(d_vals)[:24]
        cands = [
            (float(d_vals[k]), species[int(j_idx[k])], vecs[int(j_idx[k]), int(s_idx[k])])
            for k in order
        ]
        # Expand to a natural shell gap > 0.05 A so symmetric shells are never sliced mid-tie.
        cut_idx = min(6, len(cands))
        while cut_idx < min(12, len(cands)) and (cands[cut_idx][0] - cands[cut_idx - 1][0]) < 0.05:
            cut_idx += 1
        while cut_idx < len(cands) and abs(cands[cut_idx][0] - cands[cut_idx - 1][0]) < 0.02:
            cut_idx += 1
        top = cands[:cut_idx]
        if len(top) < 3:
            continue

        top_coords = np.stack([item[2] for item in top])
        top_pw = np.linalg.norm(top_coords[:, None, :] - top_coords[None, :, :], axis=2)
        top_keys: list[tuple[float, str, tuple[float, ...]]] = []
        for a, (da, spa, _) in enumerate(top):
            other_d = tuple(sorted(float(top_pw[a, b]) for b in range(len(top)) if b != a))
            top_keys.append((da, spa, other_d))

        for a in range(len(top)):
            for b in range(len(top)):
                if a == b or not _chiral_rank_lt(top_keys[a], top_keys[b]):
                    continue
                for c in range(len(top)):
                    if c in (a, b) or not _chiral_rank_lt(top_keys[b], top_keys[c]):
                        continue
                    det = float(np.linalg.det(np.stack([top[a][2], top[b][2], top[c][2]])))
                    if abs(det) >= 0.1:
                        sgn = 1 if det > 0.0 else -1
                        sigs.append(
                            (
                                species[i],
                                top[a][1],
                                top[b][1],
                                top[c][1],
                                _quantize(top[a][0], 1),
                                _quantize(top[b][0], 1),
                                _quantize(top[c][0], 1),
                                sgn,
                            )
                        )
    sigs.sort()
    return [list(item) for item in sigs]


def canonicalize_structure(
    structure_input: dict[str, Any] | str | Structure,
    *,
    decimals: int = 3,
    schema: str = STRUCT_V5,
) -> str:
    """Compute an SE(3)-, primitive-cell-, symmetry-, and format-invariant crystal SHA-256 hash.

    ``matseal-struct-v4`` sorted lengths and angles independently, so lattices that differ only
    in which angle lies between which axes shared a digest. It is kept only to recompute
    existing digests. Distances are rounded, so inputs near a rounding boundary may still
    produce different digests after low-precision export.
    """
    if schema not in (STRUCT_V4, STRUCT_V5):
        raise ValueError(f"Unsupported structure schema: {schema}")
    struct = parse_structure_input(structure_input)
    reduced = _to_primitive_niggli(struct)
    lat = reduced.lattice
    spg = _symmetry_number(reduced)

    # Hash sorted Niggli lattice invariants of the primitive cell, element-labeled
    # minimum-image pairwise distances, spacegroup symmetry (up to 64 sites), and signed
    # local tetrahedron handedness for Sohncke or unanalyzed (>64-site) structures.
    dmat = reduced.distance_matrix
    species = [site.specie.symbol for site in reduced.sites]
    n_sites = len(reduced)
    pairs: list[tuple[str, str, float]] = []
    for i in range(n_sites):
        for j in range(i + 1, n_sites):
            sp_a, sp_b = sorted((species[i], species[j]))
            pairs.append((sp_a, sp_b, _quantize(float(dmat[i, j]), decimals)))
    pairs.sort()

    chiral = _chiral_signature(reduced) if (spg == 0 or spg in SOHNCKE_SPACEGROUPS) else []
    lattice_payload: dict[str, Any] = {"volume": _quantize(lat.volume, 1)}
    if schema == STRUCT_V4:
        lattice_payload["lengths"] = [_quantize(x, decimals) for x in sorted(lat.abc)]
        lattice_payload["angles"] = [_quantize(x, 1) for x in sorted(lat.angles)]
    else:
        # Pair each length with its opposite angle: (a, alpha), (b, beta), (c, gamma). The
        # sorted pairs are independent of axis order and still determine the cell.
        lattice_payload["axes"] = sorted(
            [_quantize(length, decimals), _quantize(angle, 1)]
            for length, angle in zip(lat.abc, lat.angles, strict=True)
        )
    payload = {
        "schema": schema,
        "reduced_formula": reduced.composition.reduced_formula,
        "num_sites": n_sites,
        "spg_number": spg,
        "lattice": lattice_payload,
        "pairs": pairs,
        "chiral": chiral,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def canonicalize_record(
    record: dict[str, Any],
    *,
    include_source_id: bool = False,
    structure_schema: str = STRUCT_V5,
) -> CanonicalMaterialRecord:
    """Canonicalize a raw materials property record for content-addressed Merkle hashing.

    Pass ``structure_schema=STRUCT_V4`` to rebuild a legacy ``matseal-canonical-v1`` record.
    """
    if structure_schema not in (STRUCT_V4, STRUCT_V5):
        raise ValueError(f"Unsupported structure schema: {structure_schema}")
    legacy = structure_schema == STRUCT_V4
    formula = str(
        record.get("formula") or record.get("reduced_formula") or record.get("composition") or ""
    ).strip()
    structure_raw = (
        record.get("structure")
        or record.get("structure_dict")
        or record.get("structure_cif")
        or record.get("atoms")
    )

    struct_digest: str | None = None
    if structure_raw is not None:
        struct_obj = parse_structure_input(structure_raw)
        if not formula:
            formula = struct_obj.composition.reduced_formula
        struct_digest = canonicalize_structure(struct_obj, schema=structure_schema)

    if not formula:
        raise ValueError("Record must include 'formula', 'reduced_formula', or crystal structure.")

    reduced_formula = Composition(formula).reduced_formula
    prop_type = str(record["property_type"]).strip().lower()
    norm_val, norm_unit = normalize_quantity(
        prop_type,
        float(record["value"]),
        str(record["unit"]),
    )
    fidelity = str(record.get("method_fidelity") or "unspecified").strip().lower()
    functional = str(record.get("functional") or "").strip().lower()
    raw_source = str(record.get("record_id") or record.get("source_id") or "")
    source_id = raw_source if include_source_id else ""

    return CanonicalMaterialRecord(
        schema_version=RECORD_V1 if legacy else RECORD_V2,
        reduced_formula=reduced_formula,
        property_type=prop_type,
        canonical_value=norm_val,
        canonical_unit=norm_unit,
        method_fidelity=fidelity,
        functional=functional,
        structure_digest=struct_digest,
        structure_schema=None if legacy or struct_digest is None else structure_schema,
        source_id=source_id,
    )


def canonical_digest(
    record: dict[str, Any] | CanonicalMaterialRecord,
    *,
    include_source_id: bool = False,
) -> str:
    """Return the canonical SHA-256 hex digest of a material property record."""
    canon = (
        record
        if isinstance(record, CanonicalMaterialRecord)
        else canonicalize_record(record, include_source_id=include_source_id)
    )
    payload = canon.model_dump(mode="json")
    if canon.schema_version == RECORD_V1:
        # V1 predates structure_schema. Reject it rather than leave the field unauthenticated.
        if payload.pop("structure_schema") is not None:
            raise ValueError("matseal-canonical-v1 records cannot carry structure_schema.")
    elif canon.schema_version != RECORD_V2:
        raise ValueError(f"Unsupported canonical record schema: {canon.schema_version}")
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
