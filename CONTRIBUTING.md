# Contributing to MatSeal

Thank you for your interest in contributing to **MatSeal**. We welcome bug reports, documentation improvements, reproducible crystallographic edge cases, and well-scoped code contributions.

## Before Writing Code: Discuss First

Please avoid opening unsolicited Pull Requests for new features or design changes. Direct pushes to `main` are disabled for everyone, and PRs must pass CI before merging.

1. **Questions & General Ideas:** Start a thread in [GitHub Discussions](https://github.com/bl3ck/matseal/discussions).
2. **Bug Reports:** Open an issue using the **Bug Report** template (`bug`, `needs-triage`) with a minimal reproducible Python or CLI snippet.
3. **New Features, Schema Changes, or Refactors:** Open an issue using the **Feature / Design Proposal** template (`enhancement`, `needs-triage`) first. Wait for maintainer triage and agreement (`ready-for-pr`) before opening a PR so your work does not get rejected or duplicated.
4. **When You Can Open a PR Directly:** Small typo/documentation fixes, test additions, or issues already tagged `ready-for-pr`, `good first issue`, or `help wanted` (comment on the issue first so others know you are picking it up).

## Schema & Cryptographic Stability Rules

MatSeal is a provenance and verification library, so silent digest changes break downstream verification:

- **Canonical Crystal Hashing (`matseal.canonical`):** Any change affecting canonical JSON payloads, `spglib` tolerances, chiral criteria, or distance quantization must preserve compatibility or introduce an explicit schema version bump (`matseal-struct-v4` -> `v5`), accompanied by `93,902`-crystal / CIF-POSCAR regression checks.
- **Merkle Trees & Envelopes (`matseal.merkle`, `matseal.pqc`):** Preserve RFC 6962 `0x00`/`0x01` domain separation, `MATSEAL-FIPS204-V1` framing, and `pqcrypto` / `mldsa` cross-backend compatibility.
- **Zero-Pickle Invariant (`matseal.weights`):** Never introduce `pickle` or `torch.load` in runtime loading paths (`safetensors` only).

## Development Workflow

1. Fork [bl3ck/matseal](https://github.com/bl3ck/matseal) and create a focused branch from `main`.
2. Set up the local environment:

   ```bash
   make setup
   source .venv/bin/activate
   ```

3. Make focused, minimal changes and add unit tests in `tests/` covering both passing behavior and failure/tamper paths.
4. Run the full local verification suite (matches GitHub CI):

   ```bash
   make check
   ```

   This runs `ruff check src tests scripts`, `ruff format --check src tests scripts`, and `pytest -v`.
5. Keep PRs small and single-purpose. Reference the related issue in your PR description using `Fixes #<number>` or `Towards #<number>`.

## AI-Assisted Contributions

If you use AI coding assistants to draft code, tests, or documentation:

- You must personally read, understand, test, and verify every line you submit.
- Do not submit unreviewed bulk refactors or AI-generated PR summaries you cannot defend technically.
- Disclose AI assistance honestly in your PR description if used materially.

## Security Issues

Do **not** report security vulnerabilities (such as signature verification bypasses, canonicalization collisions exploitable for spoofing, or unsafe deserialization) in public issues or discussions. Follow [SECURITY.md](SECURITY.md).

## Releasing (Maintainers)

Releases are restricted to the repository owner (`bl3ck`) via protected `v*` tags, GoReleaser (`.goreleaser.yaml`), and the `pypi` deployment environment:

1. Update [CHANGELOG.md](CHANGELOG.md) and bump `[project].version` in `pyproject.toml` (and fallback `__version__`) via a reviewed PR into `main`.
2. From clean `main`, run `make release VERSION=x.y.z` to push the annotated `vx.y.z` tag.
3. `.github/workflows/publish.yml` verifies tag alignment and tests, creates the GitHub Release via GoReleaser, and awaits owner approval on the `pypi` environment before publishing to PyPI.

## Licensing

By submitting a pull request to MatSeal, you agree that your contributions will be licensed under the project's [MIT License](LICENSE).
