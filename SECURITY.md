# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability, please report it responsibly:

1. **Do not** open a public GitHub issue
2. Email the project maintainer directly (see GitHub profile)
3. Include a detailed description of the vulnerability
4. Include steps to reproduce if applicable
5. Allow reasonable time for a fix before public disclosure

## Scope

This project is a research-grade CUDA inference engine. Security considerations include:

- Memory safety in CUDA kernels
- Buffer overflows in tensor operations
- Unsafe deserialization of model files
- Information leakage through timing side channels

## Supported Versions

| Version | Status |
|---------|--------|
| 0.x (pre-release) | Research phase; no security guarantees |

## Disclosure Policy

We follow coordinated disclosure. Security fixes will be released as patch
versions with appropriate CVE identifiers where applicable.