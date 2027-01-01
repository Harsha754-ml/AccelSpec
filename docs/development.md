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

Collectors measure system, NVIDIA GPU and CUDA compiler facts. Framework probes use Python package metadata and time-bounded subprocesses. Pydantic models define the exchange schemas. The compatibility engine applies the packaged `src/accelspec/_rules/v1.json` observation rules. The workload requirements evaluator consumes framework observations from a diagnosis or manifest. It makes no subprocess calls. Manifests preserve facts and findings, reports render them, and Typer commands use the same SDK available to Python callers.

When adding a probe, provide a fixture for missing tooling and malformed results alongside the successful case. Keep raw subprocess errors out of shared fields. Scope each rule to the evidence it actually checks. Use pinned upstream requirements with explicit supported versions before adding version-based compatibility conclusions.

## GitHub Actions

The AccelSpec CI matrix checks Windows and Linux without a GPU. The composite action in the repository root writes a JSON report from its own Python environment for runner diagnostics. With this repository checked out, use the following step.

```yaml
- uses: ./
  id: gpu
  with:
    output: runner-gpu.json
```

Read the output path from `steps.gpu.outputs.report`. Artifact publishing is a separate workflow step controlled by the workflow author.

### CPU-only hosted CI

Use a framework-only profile for import and probe preflight on ordinary hosted runners. Save the following as `.github/accelspec/cpu.toml`.

```toml
schema_version = "1.0"
require_framework = ["pytorch"]
```

The workflow below assumes your repository has a uv lockfile with a CPU-compatible PyTorch build and uses Python 3.12. It installs AccelSpec in the project's environment after syncing. The source reference targets `main` after workload profiles land. Set it to the feature branch to test a preview, or replace it with a pinned release once the feature ships.

```yaml
name: ML preflight
on: [push, pull_request]
permissions:
  contents: read
jobs:
  preflight:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@34e114876b0b11c390a56381ad16ebd13914f8d5 # v4.3.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@37802adc94f370d6bfd71619e3f0bf239e1f3b78 # v7.6.0
        with:
          version: "0.9.24"
          python-version: "3.12"
      - run: uv sync --locked
      - run: uv pip install --python .venv/bin/python "accelspec @ git+https://github.com/Harsha754-ml/AccelSpec.git@main"
      - name: Check required framework
        run: .venv/bin/python -m accelspec.cli validate --profile .github/accelspec/cpu.toml --json > preflight.json
      - name: Upload diagnostic evidence
        if: ${{ !cancelled() }}
        uses: actions/upload-artifact@v4
        with:
          name: ml-preflight
          path: preflight.json
```

For a pip-based project, install the project's requirements and AccelSpec into the same virtual environment, then run `python -m accelspec.cli validate --require-framework pytorch` with that environment's Python. In an activated Windows virtual environment, the same command works with `python` or the explicit interpreter path `.venv\Scripts\python.exe`.

### Self-hosted GPU CI

Use a trusted, provisioned Linux runner with the custom `gpu` label and a lockfile selecting a GPU-enabled PyTorch build. Save the following as `.github/accelspec/gpu.toml`.

```toml
schema_version = "1.0"
require_gpu = ["pytorch"]
require_verified_gpu = ["pytorch"]
```

This workflow runs on manual dispatch. The first step checks visibility alone. The profile in the next step adds a correctness requirement and the command explicitly opts in to GPU execution. The HTML report reuses the saved validation evidence. Enable artifact upload only when your repository's artifact access and retention are appropriate for this diagnostic data. [GitHub workflow artifacts](https://docs.github.com/en/actions/tutorials/store-and-share-data)

```yaml
name: GPU preflight
on: workflow_dispatch
permissions:
  contents: read
jobs:
  gpu-preflight:
    runs-on: [self-hosted, linux, gpu]
    steps:
      - uses: actions/checkout@34e114876b0b11c390a56381ad16ebd13914f8d5 # v4.3.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@37802adc94f370d6bfd71619e3f0bf239e1f3b78 # v7.6.0
        with:
          version: "0.9.24"
          python-version: "3.12"
      - run: uv sync --locked
      - run: uv pip install --python .venv/bin/python "accelspec @ git+https://github.com/Harsha754-ml/AccelSpec.git@main"
      - name: Check GPU visibility
        run: .venv/bin/python -m accelspec.cli validate --require-gpu pytorch --json > "$RUNNER_TEMP/gpu-visibility.json"
      - name: Verify GPU correctness
        run: .venv/bin/python -m accelspec.cli validate --profile .github/accelspec/gpu.toml --verify-gpu --json > "$RUNNER_TEMP/gpu-execution.json"
      - name: Render available evidence
        if: ${{ !cancelled() }}
        shell: bash
        run: |
          evidence="$RUNNER_TEMP/gpu-execution.json"
          if [[ ! -s "$evidence" ]]; then evidence="$RUNNER_TEMP/gpu-visibility.json"; fi
          if [[ -s "$evidence" ]]; then
            .venv/bin/python -m accelspec.cli report --manifest "$evidence" --format html > "$RUNNER_TEMP/gpu-report.html"
          fi
      - name: Upload diagnostic evidence
        if: ${{ !cancelled() }}
        uses: actions/upload-artifact@v4
        with:
          name: gpu-preflight
          path: |
            ${{ runner.temp }}/gpu-visibility.json
            ${{ runner.temp }}/gpu-execution.json
            ${{ runner.temp }}/gpu-report.html
```

Validation exits `0` when all required checks and general validation pass, `1` for an unmet requirement or failing compatibility finding, and `2` for invalid usage, manifest input, or profile input. GitHub Actions marks a step failed for either nonzero status. Exit `1` still produces JSON evidence. Adding `--strict` also fails on general compatibility warnings and unknowns.

## Proposed roadmap

1. **0.3.0** Workload validation and reusable profiles, clearer CLI and diagnostic recommendations, GitHub Actions examples, container and environment detection, local GPU telemetry snapshots, better offline HTML reports, and public documentation.
2. **0.4.0** AMD ROCm and Intel oneAPI/XPU probes, Linux GPU verification, TensorFlow and JAX correctness checks, and bounded benchmark comparisons, history, and regression analysis.
3. **0.5.0** Local monitoring, environment comparison visualizations, diagnostic history, configurable policies, reproducibility reports, and extensible collector and benchmark interfaces.
