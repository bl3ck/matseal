# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.x` (`main` / latest PyPI release) | Yes |

## Threat Model Reminder

MatSeal provides **post-signing integrity, provenance binding, and safe zero-pickle tensor deserialization**. It detects unauthorized changes to canonical crystal records, conformal calibrators, or weights made after a custodian signs a bundle; pre-signing data errors require domain plausibility validation before sealing.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue or discussion for security bugs (for example ML-DSA verification bypasses, Merkle second-preimage issues, subset proof forgery, or unsafe deserialization).

Instead, report vulnerabilities privately through [GitHub Private Vulnerability Reporting](https://github.com/bl3ck/matseal/security/advisories/new).

Please include:
- A minimal reproducible script or CLI invocation
- Affected version (`matseal --version` / commit SHA) and backend (`pqcrypto` or `mldsa`)
- Expected vs. observed verification behavior
