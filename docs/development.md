# Development

Use Python 3.12 and uv from the repository root. Packaging preserves the Python 3.11 minimum. The CI matrix includes Python 3.11 and 3.12 on Windows and Linux and checks an isolated installation from the built wheel.

```console
uv sync --locked --group docs
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run --group docs mkdocs build --strict
uv build
```

## Architecture

Collectors measure system, NVIDIA GPU and CUDA compiler facts. Framework probes use Python package metadata and time-bounded subprocesses. Pydantic models define the exchange schemas. The compatibility engine applies the packaged `src/accelspec/_rules/v1.json` observation rules. Manifests preserve facts and findings, reports render them, and Typer commands use the same SDK available to Python callers.

When adding a probe, provide a fixture for missing tooling and malformed results alongside the successful case. Keep raw subprocess errors out of shared fields. Scope each rule to the evidence it actually checks. Use pinned upstream requirements with explicit supported versions before adding version-based compatibility conclusions.

## GitHub Actions

The CI matrix checks Windows and Linux. It can run without a GPU. A composite action in the repository root writes a JSON report locally on a runner. With this repository checked out, use:

```yaml
- uses: ./
  id: gpu
  with:
    output: runner-gpu.json
```

Read the output path from `steps.gpu.outputs.report`. Artifact publishing is a separate workflow step controlled by the workflow author.

## Roadmap

1. Run the hosted CI matrix before publishing.
2. Test Linux NVIDIA collection on real hardware and validate AMD display inventory on an AMD system.
3. Verify installed TensorFlow and JAX CUDA paths and investigate AMD and Intel compute probes.
4. Extend compatibility rules with sourced, release-specific requirements.
