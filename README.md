# MatSeal

[![PyPI version](https://img.shields.io/pypi/v/matseal.svg)](https://pypi.org/project/matseal/)
[![Release](https://img.shields.io/github/v/release/bl3ck/matseal)](https://github.com/bl3ck/matseal/releases)
[![CI](https://github.com/bl3ck/matseal/actions/workflows/ci.yml/badge.svg)](https://github.com/bl3ck/matseal/actions/workflows/ci.yml)

Tamper-evident hashing, subset proofs, post-quantum signatures, and zero-pickle model manifests for computational materials pipelines.

## Overview

Materials research groups routinely convert crystal structures between CIF, POSCAR, JSON, primitive cells, and supercells, mix units like `meV` and `eV`, and share PyTorch models using unsafe `pickle` checkpoints with unsigned calibration files. Standard SHA-256 checksums break on valid format or unit conversions and cannot verify subsets without sending the whole dataset.

**MatSeal** solves this in four parts:

1. **Format- and Cell-Invariant Crystal Hashing (`matseal.canonical`):** Reduces each crystal to a primitive Niggli cell (`spglib`), hashes pairwise distances and chiral handedness (`matseal-struct-v4`), and normalizes units via `pint` (`99.8%` CIF/POSCAR match at `0.001 A`, `100.0%` at `0.01 A`, `100.0%` across `812` supercells, and `0` cross-spacegroup collisions across all `93,902` NIST JARVIS-DFT-3D crystals).
2. **Merkle Subset Proofs (`matseal.merkle`):** Packs canonical digests into an RFC 6962 binary Merkle tree (`0x00` leaf / `0x01` internal node) so custodians can run `export-subset` for one chemical formula with compact `O(log N)` proofs instead of sharing private records.
3. **NIST FIPS 204 Post-Quantum Signatures (`matseal.pqc`):** Signs dataset and model manifests with ML-DSA-44, ML-DSA-65, or ML-DSA-87 (`pqcrypto` or pure-Python `mldsa`).
4. **Zero-Pickle Model Manifests (`matseal.weights`):** Saves weights in `safetensors` (zero `pickle`) and binds tensor shapes, dtypes, `calibrator.json`, and the dataset Merkle root inside a signed Model Bill of Materials (MBOM). On `7,069` `MatPoisonBench` records, MatSeal blocks `100%` of post-signing unit spoofs, calibration tampering, and weight corruption in `1.36` to `3.00 ms`.

Scope note: MatSeal checks integrity **after** a dataset or model is signed. Catching physics or unit errors present **before** signing is handled by domain checks such as `MatGraphVerify`.

## Installation

Install from [PyPI](https://pypi.org/project/matseal/):

```bash
pip install matseal
```

With optional PyTorch tensor conversion support (`model.state_dict()`):

```bash
pip install "matseal[torch]"
```

### From Source (Development and Benchmarks)

```bash
git clone https://github.com/bl3ck/matseal.git
cd matseal
make setup
source .venv/bin/activate
make check
```

## CLI Quickstart

```bash
# 1. Generate ML-DSA-65 keypair
matseal keygen --algorithm ML-DSA-65 --out-dir ./keys

# 2. Canonicalize and sign a materials dataset
matseal sign-dataset \
  --records dataset.jsonl \
  --secret-key ./keys/matseal.sk.json \
  --out dataset_bundle.sig.json

# 3. Export a redacted subset bundle for one formula (excluding unrelated records)
matseal export-subset \
  --bundle dataset_bundle.sig.json \
  --formula Fe2O3 \
  --out fe2o3_subset.sig.json

# 4. Verify the redacted subset against the signed Merkle root
matseal verify-subset \
  --bundle fe2o3_subset.sig.json \
  --public-key ./keys/matseal.pk.json

# 5. Seal model weights and bind them to the signed dataset root
matseal seal-model \
  --weights model.npz \
  --secret-key ./keys/matseal.sk.json \
  --arch MatGraphVerify-GNN \
  --dataset-bundle dataset_bundle.sig.json \
  --out-dir ./sealed

# 6. Verify model signature, file hashes, tensor schema, and dataset binding
matseal verify-model \
  --manifest ./sealed/matseal_mbom.sig.json \
  --public-key ./keys/matseal.pk.json

# 7. Run MatPoisonBench evaluation (or full paper audit via make reproduce)
make bench
```

## Python API (PyTorch and Conformal GNNs)

`seal_tensors` converts NumPy arrays and PyTorch tensors (`model.state_dict()`) directly into `safetensors` without importing `pickle` or requiring a `torch` runtime dependency:

```python
from pathlib import Path
from matseal import generate_keypair, load_verified_tensors, seal_tensors

kp = generate_keypair("ML-DSA-65")

# Seal PyTorch GNN weights, conformal calibrator JSON, and dataset Merkle root
weights_path, manifest_path, envelope = seal_tensors(
    model.state_dict(),
    out_dir=Path("./sealed"),
    keypair=kp,
    model_arch="CrystalPlausibilityGNN",
    dataset_merkle_root=signed_dataset_root,
    dataset_record_count=93902,
    calibrator_path=Path("./calibrator.json"),
)

# Verify ML-DSA signature, hashes, schema, and dataset binding
manifest, numpy_state_dict = load_verified_tensors(
    manifest_path,
    kp.public_key,
    calibrator_path=Path("./calibrator.json"),
    expected_key_id=kp.key_id,
    expected_dataset_root=signed_dataset_root,
)
```

## Paper

The preprint LaTeX source is in [`paper/main.tex`](https://github.com/bl3ck/matseal/blob/main/paper/main.tex). Compile `paper/main.pdf` locally with:

```bash
make paper
```

## Changelog and Releases

Merges to `main` automatically publish versioned Release Candidates (`vX.Y.Z-rc.N`) on [GitHub Releases](https://github.com/bl3ck/matseal/releases), and promoted finals publish to PyPI and GitHub Releases via GoReleaser. Historical release notes are also summarized in [CHANGELOG.md](https://github.com/bl3ck/matseal/blob/main/CHANGELOG.md).

## Contributing and Security

See [CONTRIBUTING.md](https://github.com/bl3ck/matseal/blob/main/CONTRIBUTING.md) for how to open Discussions, Bug Reports, or Feature Proposals before creating PRs. For security vulnerabilities, please follow [SECURITY.md](https://github.com/bl3ck/matseal/blob/main/SECURITY.md) instead of opening a public issue.

## License

MIT License. See [LICENSE](https://github.com/bl3ck/matseal/blob/main/LICENSE).
