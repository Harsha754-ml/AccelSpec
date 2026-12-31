# Security policy

Version 0.2.0 is the current alpha release line. Security fixes are developed on the default branch.

## Report a vulnerability privately

Use GitHub's private reporting form under **Security and quality → Advisories → Report a vulnerability** when it is available. If the feature is unavailable, open an issue asking for a private contact and omit the vulnerability details. Include the affected version, platform, impact, and a minimal redacted reproduction in the private report. [AccelSpec advisories](https://github.com/Harsha754-ml/AccelSpec/security/advisories)

## Diagnostic boundaries

AccelSpec does not upload diagnostics. Reports can still contain hardware and environment details. Review them before sharing. The framework probes execute locally installed Python code in a subprocess to contain failures. Use trusted environments. GPU execution checks and timing workloads require explicit opt-in.
