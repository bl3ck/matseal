# MatSeal

[![PyPI version](https://img.shields.io/pypi/v/matseal.svg)](https://pypi.org/project/matseal/)
[![CI](https://github.com/bl3ck/matseal/actions/workflows/ci.yml/badge.svg)](https://github.com/bl3ck/matseal/actions/workflows/ci.yml)

Post-quantum cryptographic provenance, canonical crystal Merkle proofs, and zero-pickle artifact sealing for materials informatics.

## Overview

Materials machine learning pipelines frequently exchange crystal structures across differing file encodings (CIF, POSCAR, pymatgen dictionaries), heterogeneous property units (`meV` vs. `eV`), and serialized model checkpoints (`pickle` / `torch.load`). `MatSeal` provides four deterministic primitives to secure materials data and model supply chains:

1. **Canonical Crystal & Property Hashing (`matseal.canonical`)**: Normalizes composition formulas, coordinates, lattice vectors, and physical units via `pymatgen-core` and `pint` before SHA-256 hashing so semantically identical records produce identical digests.
2. **RFC 6962 Domain-Separated Merkle Trees (`matseal.merkle`)**: Builds binary Merkle trees with `0x00` leaf prefixes and `0x01` internal node prefixes to prevent second-preimage attacks and support selective subset verification by formula without disclosing full proprietary datasets.
3. **NIST FIPS 204 ML-DSA Signing (`matseal.pqc`)**: Signs canonical dataset manifests and model manifests with ML-DSA-44, ML-DSA-65, or ML-DSA-87 (`pqcrypto`), with cross-library verification support (`pqcrypto` or pure-Python `mldsa`).
4. **Zero-Pickle Safetensors MBOM Sealing (`matseal.weights`)**: Serializes weights exclusively via `safetensors`, binds tensor shapes, dtypes, SHA-256 digests, optional conformal calibrator hashes, and dataset Merkle roots inside a signed Model Bill of Materials (MBOM).

## Installation

Install from [PyPI](https://pypi.org/project/matseal/):

```bash
pip install matseal
```

With optional PyTorch tensor conversion support (`model.state_dict()`):

```bash
pip install "matseal[torch]"
```

### From Source (Development & Benchmarks)

```bash
git clone https://github.com/bl3ck/matseal.git
cd matseal
make setup
source .venv/bin/activate
```

Run checks and unit tests:

```bash
make check
```

## CLI Quickstart

```bash
# 1. Generate ML-DSA-65 keypair
matseal keygen --algorithm ML-DSA-65 --out-dir ./keys

# 2. Canonicalize and sign a materials dataset
matseal sign-dataset --records dataset.jsonl --secret-key ./keys/matseal.sk.json --out dataset_bundle.sig.json

# 3. Verify a filtered chemical subset (for example Fe2O3) against the signed Merkle root
matseal verify-subset --bundle dataset_bundle.sig.json --public-key ./keys/matseal.pk.json --formula Fe2O3

# 4. Seal model weights (.safetensors or .npz) and bind them to the signed dataset root
matseal seal-model --weights model.npz --secret-key ./keys/matseal.sk.json --arch MatGraphVerify-GNN --dataset-bundle dataset_bundle.sig.json --out-dir ./sealed

# 5. Verify model signature, file hashes, tensor schema, and dataset binding
matseal verify-model --manifest ./sealed/matseal_mbom.sig.json --public-key ./keys/matseal.pk.json

# 6. Run MatPoisonBench adversarial tamper and PQC scaling evaluation
make bench
```

## Framework Integration (PyTorch & Conformal GNNs)

`seal_tensors` natively converts NumPy arrays and PyTorch tensors (`model.state_dict()`) directly into `safetensors` without importing `pickle` or requiring a hard `torch` runtime dependency:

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

# Verify ML-DSA signature, hashes, schema, and dataset binding before loading weights
manifest, numpy_state_dict = load_verified_tensors(
    manifest_path,
    kp.public_key,
    calibrator_path=Path("./calibrator.json"),
    expected_key_id=kp.key_id,
    expected_dataset_root=signed_dataset_root,
)
```

## Paper

The preprint source and compiled PDF are available in [`paper/main.tex`](https://github.com/bl3ck/matseal/blob/main/paper/main.tex) and [`paper/main.pdf`](https://github.com/bl3ck/matseal/blob/main/paper/main.pdf).

## License

MIT License. See [LICENSE](LICENSE).
