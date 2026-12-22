"""Symmetry- and unit-invariant canonical digests for crystal structures and material claims."""

from __future__ import annotations

import contextlib
import hashlib
import json
from typing import Any

import pint
import spglib
import spglib.error
from pydantic import BaseModel, Field
from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifParser

UREG = pint.UnitRegistry()
UREG.define("atom = [entity]")

CANONICAL_UNITS: dict[str, str] = {
    "band_gap": "eV",
    "formation_energy": "eV / atom",
    "bulk_modulus": "GPa",
    "density": "g / cm ** 3",
}


class CanonicalMaterialRecord(BaseModel):
    """Canonicalized materials claim whose SHA-256 digest is format- and unit-invariant."""

    schema_version: str = Field(default="matseal-canonical-v1")
    reduced_formula: str
    property_type: str
    canonical_value: float
    canonical_unit: str
    method_fidelity: str = Field(default="unspecified")
    functional: str = Field(default="")
    structure_digest: str | None = Field(default=None)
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
            return CifParser.from_str(text, frac_tolerance=0.0).parse_structures(
                primitive=False
            )[0]
        return Structure.from_str(text, fmt="poscar")
    raise TypeError(f"Unsupported structure input type: {type(structure_input)!r}")


def _symmetry_number(struct: Structure, *, max_sites: int = 32, symprec: float = 1e-3) -> int:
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


def canonicalize_structure(
    structure_input: dict[str, Any] | str | Structure,
    *,
    decimals: int = 3,
) -> str:
    """Compute an SE(3)-, symmetry-, and format-invariant SHA-256 crystal digest."""
    struct = parse_structure_input(structure_input)
    reduced = struct.get_reduced_structure()
    lat = reduced.lattice

    # Hash sorted Niggli lattice invariants, element-labeled minimum-image pair distances,
    # and spacegroup symmetry (for primitive cells <=32 sites) so axis swaps, origin shifts,
    # and CIF rounding noise preserve identity while chiral enantiomorphs remain distinct.
    dmat = reduced.distance_matrix
    species = [site.specie.symbol for site in reduced.sites]
    n_sites = len(reduced)
    pairs: list[tuple[str, str, float]] = []
    for i in range(n_sites):
        for j in range(i + 1, n_sites):
            sp_a, sp_b = sorted((species[i], species[j]))
            pairs.append((sp_a, sp_b, _quantize(float(dmat[i, j]), decimals)))
    pairs.sort()

    lattice_payload = {
        "lengths": [_quantize(x, decimals) for x in sorted(lat.abc)],
        "angles": [_quantize(x, 1) for x in sorted(lat.angles)],
        "volume": _quantize(lat.volume, 1),
    }
    payload = {
        "schema": "matseal-struct-v3",
        "reduced_formula": reduced.composition.reduced_formula,
        "num_sites": n_sites,
        "spg_number": _symmetry_number(reduced),
        "lattice": lattice_payload,
        "pairs": pairs,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def canonicalize_record(
    record: dict[str, Any],
    *,
    include_source_id: bool = False,
) -> CanonicalMaterialRecord:
    """Canonicalize a raw materials property record for content-addressed Merkle hashing."""
    formula = str(
        record.get("formula")
        or record.get("reduced_formula")
        or record.get("composition")
        or ""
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
        struct_digest = canonicalize_structure(struct_obj)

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
        reduced_formula=reduced_formula,
        property_type=prop_type,
        canonical_value=norm_val,
        canonical_unit=norm_unit,
        method_fidelity=fidelity,
        functional=functional,
        structure_digest=struct_digest,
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
    encoded = json.dumps(
        canon.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
