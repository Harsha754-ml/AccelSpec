# Contributing

Use Python 3.12 and uv for local development. The supported CI matrix also includes Python 3.11.

```console
uv sync --locked --group docs
uv run --no-sync pytest
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy src
uv run --no-sync mkdocs build --strict
uv build --no-sources
```

## Changes and tests

- Keep operating-system collection, framework probing, rule evaluation, and rendering separate.
- Use fixtures for hardware-specific tests. Cover missing tools, timeouts, unparseable output, and other failure cases where relevant.
- Describe the exact platform, GPU and framework build for live verification. Label fixture coverage separately from hardware results.
- Keep GPU execution opt-in. Choose bounded work and avoid installing frameworks or changing drivers as part of a diagnostic.
- In pull requests, describe changes to public behavior, compatibility findings, or exported schemas. Include the commands you ran.

## Diagnostics and disclosure

Keep raw diagnostics in an ignored directory such as `local-reports/`. Review every report before sharing it. Keep credentials, usernames, paths, device identifiers, and other identifying context out of fixtures and issues. Follow the [security policy](SECURITY.md) for potential vulnerabilities.
