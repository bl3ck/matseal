"""NIST FIPS 204 (ML-DSA) post-quantum key management, signing, and offline verification."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import mldsa
import pqcrypto.sign.ml_dsa_44 as _d44
import pqcrypto.sign.ml_dsa_65 as _d65
import pqcrypto.sign.ml_dsa_87 as _d87
from pydantic import BaseModel, Field

PqcAlgorithm = Literal["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]
VerifyBackend = Literal["auto", "pqcrypto", "mldsa"]

# V1 envelopes sign only the payload, so their ``signed_at`` is not authenticated.
# V2 envelopes also sign the header. V1 remains verifiable but is no longer produced.
ENVELOPE_V1 = "matseal-envelope-v1"
ENVELOPE_V2 = "matseal-envelope-v2"
_DOMAIN_TAG_V1 = b"MATSEAL-FIPS204-V1\x00"
_DOMAIN_TAG_V2 = b"MATSEAL-FIPS204-V2\x00"

_PQCRYPTO_MAP = {
    "ML-DSA-44": _d44,
    "ML-DSA-65": _d65,
    "ML-DSA-87": _d87,
}

_MLDSA_PARAM_MAP = {
    "ML-DSA-44": mldsa.ParameterSet.ML_DSA_44,
    "ML-DSA-65": mldsa.ParameterSet.ML_DSA_65,
    "ML-DSA-87": mldsa.ParameterSet.ML_DSA_87,
}


@dataclass(frozen=True)
class KeyPair:
    """In-memory ML-DSA signing keypair."""

    algorithm: PqcAlgorithm
    key_id: str
    public_key: bytes
    secret_key: bytes


class SignedEnvelope(BaseModel):
    """Domain-separated FIPS 204 signed JSON envelope."""

    envelope_version: str = Field(default=ENVELOPE_V1)
    algorithm: PqcAlgorithm
    key_id: str
    signed_at: str
    payload_sha256: str
    payload: dict[str, Any]
    signature_b64: str

    @property
    def authenticated_signed_at(self) -> str | None:
        """Return ``signed_at`` if this envelope version signs it, otherwise ``None``.

        Only meaningful after ``verify_envelope`` succeeds. It is the signer's own claim,
        not an independent trusted timestamp.
        """
        return self.signed_at if self.envelope_version == ENVELOPE_V2 else None


def _b64e(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _b64d(encoded: str) -> bytes:
    return base64.b64decode(encoded.encode("ascii"), validate=True)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _signing_input(
    *,
    envelope_version: str,
    algorithm: str,
    key_id: str,
    signed_at: str,
    payload: dict[str, Any],
) -> bytes:
    if envelope_version == ENVELOPE_V1:
        return _DOMAIN_TAG_V1 + _canonical_json_bytes(payload)
    if envelope_version == ENVELOPE_V2:
        return _DOMAIN_TAG_V2 + _canonical_json_bytes(
            {
                "envelope_version": envelope_version,
                "algorithm": algorithm,
                "key_id": key_id,
                "signed_at": signed_at,
                "payload": payload,
            }
        )
    raise ValueError(f"Unsupported envelope version: {envelope_version}")


def _compute_key_id(algorithm: str, public_key: bytes) -> str:
    return hashlib.sha256(algorithm.encode("ascii") + b":" + public_key).hexdigest()[:16]


def generate_keypair(algorithm: PqcAlgorithm = "ML-DSA-65") -> KeyPair:
    """Generate a NIST FIPS 204 ML-DSA keypair."""
    mod = _PQCRYPTO_MAP.get(algorithm)
    if mod is None:
        raise ValueError(f"Unsupported ML-DSA algorithm: {algorithm}")
    pk, sk = mod.keygen()
    return KeyPair(
        algorithm=algorithm,
        key_id=_compute_key_id(algorithm, pk),
        public_key=pk,
        secret_key=sk,
    )


def save_keypair(keypair: KeyPair, out_dir: Path, prefix: str = "matseal") -> tuple[Path, Path]:
    """Persist public and secret key JSON files (secret key written with mode 0600)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pub_path = out_dir / f"{prefix}.pk.json"
    sec_path = out_dir / f"{prefix}.sk.json"

    pub_doc = {
        "schema": "matseal-pk-v1",
        "algorithm": keypair.algorithm,
        "key_id": keypair.key_id,
        "public_key_b64": _b64e(keypair.public_key),
    }
    pub_path.write_text(json.dumps(pub_doc, indent=2) + "\n", encoding="utf-8")

    sec_doc = {
        "schema": "matseal-sk-v1",
        "algorithm": keypair.algorithm,
        "key_id": keypair.key_id,
        "public_key_b64": _b64e(keypair.public_key),
        "secret_key_b64": _b64e(keypair.secret_key),
    }
    fd = os.open(sec_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, (json.dumps(sec_doc, indent=2) + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    return pub_path, sec_path


def load_public_key(path: Path) -> tuple[PqcAlgorithm, str, bytes]:
    """Load public key metadata and raw key bytes from ``*.pk.json``."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    return doc["algorithm"], doc["key_id"], _b64d(doc["public_key_b64"])


def load_secret_key(path: Path) -> KeyPair:
    """Load a full ``KeyPair`` from ``*.sk.json``."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    return KeyPair(
        algorithm=doc["algorithm"],
        key_id=doc["key_id"],
        public_key=_b64d(doc["public_key_b64"]),
        secret_key=_b64d(doc["secret_key_b64"]),
    )


def sign_envelope(
    payload: dict[str, Any],
    keypair: KeyPair,
) -> SignedEnvelope:
    """Canonicalize and sign ``payload`` using ``keypair`` under FIPS 204 ML-DSA."""
    mod = _PQCRYPTO_MAP.get(keypair.algorithm)
    if mod is None:
        raise ValueError(f"Unsupported ML-DSA algorithm: {keypair.algorithm}")

    payload_bytes = _canonical_json_bytes(payload)
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    signed_at = datetime.now(UTC).isoformat()
    signing_input = _signing_input(
        envelope_version=ENVELOPE_V2,
        algorithm=keypair.algorithm,
        key_id=keypair.key_id,
        signed_at=signed_at,
        payload=payload,
    )
    sig = mod.sign(keypair.secret_key, signing_input)

    return SignedEnvelope(
        envelope_version=ENVELOPE_V2,
        algorithm=keypair.algorithm,
        key_id=keypair.key_id,
        signed_at=signed_at,
        payload_sha256=payload_sha256,
        payload=payload,
        signature_b64=_b64e(sig),
    )


def verify_envelope(
    envelope: SignedEnvelope | dict[str, Any],
    public_key: bytes,
    *,
    expected_key_id: str | None = None,
    backend: VerifyBackend = "auto",
) -> bool:
    """Verify canonical hash and FIPS 204 ML-DSA signature without trusting deserialized types."""
    env = (
        envelope
        if isinstance(envelope, SignedEnvelope)
        else SignedEnvelope.model_validate(envelope)
    )

    if expected_key_id and env.key_id != expected_key_id:
        return False

    derived_key_id = _compute_key_id(env.algorithm, public_key)
    if env.key_id != derived_key_id:
        return False

    payload_bytes = _canonical_json_bytes(env.payload)
    if hashlib.sha256(payload_bytes).hexdigest() != env.payload_sha256:
        return False

    sig = _b64d(env.signature_b64)
    try:
        signing_input = _signing_input(
            envelope_version=env.envelope_version,
            algorithm=env.algorithm,
            key_id=env.key_id,
            signed_at=env.signed_at,
            payload=env.payload,
        )
    except ValueError:
        return False

    if backend in ("auto", "pqcrypto"):
        mod = _PQCRYPTO_MAP.get(env.algorithm)
        if mod is None:
            return False
        try:
            mod.verify(public_key, signing_input, sig)
            return True
        except Exception:
            return False

    if backend == "mldsa":
        pset = _MLDSA_PARAM_MAP.get(env.algorithm)
        if pset is None:
            return False
        try:
            vk = mldsa.VerificationKey(public_key, parameters=pset)
            vk.verify(sig, signing_input)
            return True
        except Exception:
            return False

    raise ValueError(f"Unknown verification backend: {backend}")
