"""Domain-separated SHA-256 binary Merkle tree for sub-split dataset verification."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

_LEAF_DOMAIN = b"\x00"
_NODE_DOMAIN = b"\x01"
_SALTED_LEAF_TAG = b"MATSEAL-SALTED-LEAF-V1\x00"
_SALT_BYTES = 32


class ProofStep(BaseModel):
    """Single sibling step along a Merkle inclusion path."""

    position: Literal["left", "right"]
    sibling_hex: str


class MerkleProof(BaseModel):
    """Self-contained O(log N) inclusion proof for a canonical record digest."""

    leaf_index: int
    tree_size: int
    leaf_digest: str
    root_hex: str
    steps: list[ProofStep]


@dataclass(frozen=True)
class MerkleTree:
    """Immutable Merkle tree storing all level hashes for proof extraction."""

    tree_size: int
    levels: tuple[tuple[bytes, ...], ...]

    @property
    def root_hex(self) -> str:
        return self.levels[-1][0].hex()


def generate_salt() -> str:
    """Return a fresh random 256-bit leaf salt as hex."""
    return secrets.token_hex(_SALT_BYTES)


def salted_leaf_digest(record_digest: str, salt: str) -> str:
    """Commit to ``record_digest`` with ``salt`` so sibling hashes cannot be guessed."""
    salt_bytes = bytes.fromhex(salt)
    digest_bytes = bytes.fromhex(record_digest)
    if len(salt_bytes) != _SALT_BYTES or len(digest_bytes) != 32:
        raise ValueError("Leaf salt and record digest must each be 32 bytes.")
    return hashlib.sha256(_SALTED_LEAF_TAG + salt_bytes + digest_bytes).hexdigest()


def _hash_leaf(leaf_hex: str) -> bytes:
    return hashlib.sha256(_LEAF_DOMAIN + bytes.fromhex(leaf_hex)).digest()


def _hash_pair(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_DOMAIN + left + right).digest()


def build_merkle_tree(leaf_digests: list[str]) -> MerkleTree:
    """Build a domain-separated SHA-256 Merkle tree from hex leaf digests."""
    if not leaf_digests:
        raise ValueError("Cannot build Merkle tree from an empty digest list.")

    current = tuple(_hash_leaf(d) for d in leaf_digests)
    levels: list[tuple[bytes, ...]] = [current]
    while len(current) > 1:
        next_level: list[bytes] = []
        for idx in range(0, len(current), 2):
            if idx + 1 < len(current):
                next_level.append(_hash_pair(current[idx], current[idx + 1]))
            else:
                # Promote odd trailing node without duplication to avoid duplicate-leaf ambiguity.
                next_level.append(current[idx])
        current = tuple(next_level)
        levels.append(current)

    return MerkleTree(tree_size=len(leaf_digests), levels=tuple(levels))


def generate_proof(tree: MerkleTree, leaf_index: int, leaf_digest: str) -> MerkleProof:
    """Generate an inclusion proof for ``leaf_index``."""
    if leaf_index < 0 or leaf_index >= tree.tree_size:
        raise IndexError(f"Leaf index {leaf_index} out of bounds for tree size {tree.tree_size}.")

    expected_leaf_hash = _hash_leaf(leaf_digest)
    if tree.levels[0][leaf_index] != expected_leaf_hash:
        raise ValueError("Provided leaf_digest does not match tree leaf at leaf_index.")

    steps: list[ProofStep] = []
    idx = leaf_index
    for level in tree.levels[:-1]:
        if idx % 2 == 0:
            if idx + 1 < len(level):
                steps.append(ProofStep(position="right", sibling_hex=level[idx + 1].hex()))
        else:
            steps.append(ProofStep(position="left", sibling_hex=level[idx - 1].hex()))
        idx //= 2

    return MerkleProof(
        leaf_index=leaf_index,
        tree_size=tree.tree_size,
        leaf_digest=leaf_digest,
        root_hex=tree.root_hex,
        steps=steps,
    )


def _expected_positions(leaf_index: int, tree_size: int) -> list[Literal["left", "right"]]:
    """Return the sibling side at each level for ``leaf_index`` in a ``tree_size``-leaf tree."""
    positions: list[Literal["left", "right"]] = []
    idx, width = leaf_index, tree_size
    while width > 1:
        if idx % 2 == 1:
            positions.append("left")
        elif idx + 1 < width:
            positions.append("right")
        # Otherwise this is a promoted odd trailing node, which has no sibling at this level.
        idx //= 2
        width = (width + 1) // 2
    return positions


def verify_proof(
    proof: MerkleProof,
    expected_root: str | None = None,
    *,
    expected_tree_size: int | None = None,
) -> bool:
    """Verify a Merkle inclusion proof against ``expected_root`` (or ``proof.root_hex``).

    The sibling path must match the one implied by ``leaf_index`` and ``tree_size``. Pass the
    signed tree size as ``expected_tree_size`` so that the claimed position is authenticated.
    """
    target_root = expected_root or proof.root_hex
    if proof.root_hex != target_root:
        return False
    if expected_tree_size is not None and proof.tree_size != expected_tree_size:
        return False
    if not 0 <= proof.leaf_index < proof.tree_size:
        return False
    if [step.position for step in proof.steps] != _expected_positions(
        proof.leaf_index, proof.tree_size
    ):
        return False

    cur = _hash_leaf(proof.leaf_digest)
    for step in proof.steps:
        sibling = bytes.fromhex(step.sibling_hex)
        cur = _hash_pair(sibling, cur) if step.position == "left" else _hash_pair(cur, sibling)
    return cur.hex() == target_root
