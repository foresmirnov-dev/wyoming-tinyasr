# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately using GitHub Security Advisories (**Security → Advisories → Report a vulnerability**) on this repository instead of opening a public issue.

## Scope & Deployment Guidance

- `wyoming-tinyasr` does **not** provide built-in authentication or TLS. Bind to `127.0.0.1` or a trusted LAN VLAN, or place it behind a VPN/TLS proxy when exposed across untrusted networks.
- Transcript text is omitted from `INFO` logs and emitted only when `--debug` is enabled.
- Report issues with upstream `libtinyasr` / `silero_vad.onnx` directly to their respective projects.
