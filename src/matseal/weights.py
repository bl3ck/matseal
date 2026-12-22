"""Zero-pickle safetensors checkpoint sealing with ML-DSA Model Bill of Materials (MBOM)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from safetensors import safe_open
from safetensors.numpy import save_file

from matseal.pqc import KeyPair, SignedEnvelope, VerifyBackend, sign_envelope, verify_envelope


class TensorSpec(BaseModel):
    """Expected tensor shape and dtype recorded in a signed MBOM."""

    shape: list[int]
    dtype: str


class ModelManifest(BaseModel):
    """Signed Model Bill of Materials binding safetensors weights and dataset provenance."""

    schema_version: str = Field(default="matseal-mbom-v1")
    model_arch: str
    weights_filename: str
    weights_sha256: str
    dataset_merkle_root: str | None = Field(default=None)
    dataset_record_count: int | None = Field(default=None)
    calibrator_sha256: str | None = Field(default=None)
    tensors: dict[str, TensorSpec]
    extra: dict[str, Any] = Field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_numpy_dict(tensors: dict[str, Any]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, val in tensors.items():
        if isinstance(val, np.ndarray):
            out[name] = np.ascontiguousarray(val)
        elif hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
            out[name] = np.ascontiguousarray(val.detach().cpu().numpy())
        else:
            out[name] = np.ascontiguousarray(np.asarray(val))
    return out


def seal_tensors(
    tensors: dict[str, Any],
    *,
    out_dir: Path,
    keypair: KeyPair,
    model_arch: str,
    weights_filename: str = "model.safetensors",
    manifest_filename: str = "matseal_mbom.sig.json",
    dataset_merkle_root: str | None = None,
    dataset_record_count: int | None = None,
    calibrator_path: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> tuple[Path, Path, SignedEnvelope]:
    """Serialize weights via safetensors (zero pickle) and sign their MBOM with ML-DSA."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np_tensors = _to_numpy_dict(tensors)
    weights_path = out_dir / weights_filename
    save_file(
        np_tensors,
        str(weights_path),
        metadata={"matseal_schema": "matseal-mbom-v1", "model_arch": model_arch},
    )

    tensor_specs = {
        name: TensorSpec(shape=list(arr.shape), dtype=str(arr.dtype))
        for name, arr in sorted(np_tensors.items())
    }
    calibrator_sha = _sha256_file(calibrator_path) if calibrator_path else None
    manifest = ModelManifest(
        model_arch=model_arch,
        weights_filename=weights_filename,
        weights_sha256=_sha256_file(weights_path),
        dataset_merkle_root=dataset_merkle_root,
        dataset_record_count=dataset_record_count,
        calibrator_sha256=calibrator_sha,
        tensors=tensor_specs,
        extra=extra or {},
    )
    envelope = sign_envelope(manifest.model_dump(mode="json"), keypair)
    manifest_path = out_dir / manifest_filename
    manifest_path.write_text(
        json.dumps(envelope.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    return weights_path, manifest_path, envelope


def load_verified_tensors(
    manifest_path: Path,
    public_key: bytes,
    *,
    weights_dir: Path | None = None,
    calibrator_path: Path | None = None,
    expected_key_id: str | None = None,
    expected_dataset_root: str | None = None,
    backend: VerifyBackend = "auto",
) -> tuple[ModelManifest, dict[str, np.ndarray]]:
    """Verify ML-DSA MBOM signature, SHA-256 digests, and tensor schemas before loading weights."""
    env = SignedEnvelope.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))
    if not verify_envelope(env, public_key, expected_key_id=expected_key_id, backend=backend):
        raise ValueError("ML-DSA signature or payload digest verification failed for MBOM.")

    manifest = ModelManifest.model_validate(env.payload)
    if expected_dataset_root and manifest.dataset_merkle_root != expected_dataset_root:
        raise ValueError("Signed MBOM dataset_merkle_root does not match expected dataset root.")

    base_dir = weights_dir or manifest_path.parent
    weights_path = base_dir / manifest.weights_filename
    if not weights_path.exists():
        raise FileNotFoundError(f"Signed weights file missing: {weights_path}")

    actual_weights_sha = _sha256_file(weights_path)
    if actual_weights_sha != manifest.weights_sha256:
        raise ValueError("Safetensors weights SHA-256 mismatch (artifact tampered).")

    if manifest.calibrator_sha256 is not None:
        if calibrator_path is None or not calibrator_path.exists():
            raise FileNotFoundError("Signed MBOM requires calibrator artifact verification.")
        if _sha256_file(calibrator_path) != manifest.calibrator_sha256:
            raise ValueError("Calibrator SHA-256 mismatch (artifact tampered).")

    loaded: dict[str, np.ndarray] = {}
    with safe_open(str(weights_path), framework="numpy", device="cpu") as f:
        keys = sorted(f.keys())
        if keys != sorted(manifest.tensors.keys()):
            raise ValueError("Safetensors tensor keys differ from signed MBOM schema.")
        for name in keys:
            arr = f.get_tensor(name)
            spec = manifest.tensors[name]
            if list(arr.shape) != spec.shape or str(arr.dtype) != spec.dtype:
                raise ValueError(f"Tensor schema mismatch for '{name}'.")
            loaded[name] = arr

    return manifest, loaded
