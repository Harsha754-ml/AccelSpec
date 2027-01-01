"""Command-line entry point for AccelSpec."""

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from accelspec import (
    WorkloadProfile,
    compare_manifests,
    evaluate_requirements,
    generate_manifest,
    generate_report,
    get_version,
    load_manifest,
    load_profile,
)
from accelspec import diagnose as run_diagnosis
from accelspec.benchmarks import run_benchmark
from accelspec.reports import ReportFormat, report_sections
from accelspec.requirements import _parse_framework
from accelspec.schemas import FrameworkName, Manifest

app = typer.Typer(
    name="accelspec",
    help="Inspect your local GPU and Python environment.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
manifest_app = typer.Typer(
    help="Export and compare environment snapshots.", no_args_is_help=True
)
app.add_typer(manifest_app, name="manifest")

JSONOption = Annotated[bool, typer.Option("--json", help="Emit JSON on stdout.")]
VerifyOption = Annotated[
    bool,
    typer.Option(
        "--verify-gpu", help="Run small GPU correctness checks for PyTorch and Warp."
    ),
]
OutputOption = Annotated[
    Path | None, typer.Option("--output", "-o", help="Write to a new local file.")
]


def _emit(content: str, output: Path | None = None) -> None:
    if output is None:
        typer.echo(content, nl=False)
        return
    try:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    except FileExistsError:
        raise typer.BadParameter(
            "Output already exists. Choose a new file.", param_hint="--output"
        ) from None
    except OSError:
        raise typer.BadParameter(
            "Could not write the output. Check the directory and permissions.",
            param_hint="--output",
        ) from None


def _read(path: Path) -> Manifest:
    try:
        return load_manifest(path)
    except (OSError, ValueError):
        raise typer.BadParameter(
            "Could not read a valid AccelSpec v1 manifest."
        ) from None


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(get_version())
        raise typer.Exit()


def _requirement_names(
    values: list[str] | None, option: str, *, verified: bool = False
) -> list[FrameworkName]:
    try:
        return [_parse_framework(value, verified=verified) for value in values or ()]
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint=option) from None


def _read_profile(path: Path) -> WorkloadProfile:
    try:
        return load_profile(path)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--profile") from None
    except OSError:
        raise typer.BadParameter(
            "Could not read the workload profile. Check the path and permissions.",
            param_hint="--profile",
        ) from None


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            is_eager=True,
            callback=_version_callback,
            help="Show the installed version.",
        ),
    ] = False,
) -> None:
    """Inspect local hardware, GPU runtimes, and Python frameworks."""


@app.command("version")
def show_version() -> None:
    """Show the installed version."""
    typer.echo(get_version())


@app.command()
def diagnose(json_output: JSONOption = False, verify_gpu: VerifyOption = False) -> None:
    """Collect operating system, GPU, CUDA and framework diagnostics."""
    result = run_diagnosis(verify_gpu=verify_gpu)
    if json_output:
        typer.echo(result.model_dump_json(indent=2))
        return
    console = Console()
    for title, rows in report_sections(generate_manifest(result))[:-1]:
        table = Table(title=title, title_justify="left")
        table.add_column("Field", style="cyan")
        table.add_column("Value")
        for label, value in rows:
            table.add_row(Text(label), Text(value))
        console.print(table)


@app.command()
def validate(
    json_output: JSONOption = False,
    verify_gpu: VerifyOption = False,
    snapshot: Annotated[
        Path | None, typer.Option("--manifest", help="Read a saved manifest.")
    ] = None,
    strict: Annotated[
        bool, typer.Option(help="Also fail on warnings or unknown results.")
    ] = False,
    require_framework: Annotated[
        list[str] | None,
        typer.Option(help="Require a successful framework probe. Repeatable."),
    ] = None,
    require_gpu: Annotated[
        list[str] | None,
        typer.Option(help="Require a framework-visible GPU. Repeatable."),
    ] = None,
    require_verified_gpu: Annotated[
        list[str] | None,
        typer.Option(help="Require a passed PyTorch or Warp GPU check. Repeatable."),
    ] = None,
    profile: Annotated[
        Path | None,
        typer.Option(help="Read workload requirements from a TOML profile."),
    ] = None,
) -> None:
    """Evaluate scoped GPU compatibility checks and print the evidence."""
    workload = _read_profile(profile) if profile is not None else WorkloadProfile()
    frameworks = (
        *workload.require_framework,
        *_requirement_names(require_framework, "--require-framework"),
    )
    gpus = (*workload.require_gpu, *_requirement_names(require_gpu, "--require-gpu"))
    verified = (
        *workload.require_verified_gpu,
        *_requirement_names(
            require_verified_gpu, "--require-verified-gpu", verified=True
        ),
    )
    if verify_gpu and snapshot is not None:
        raise typer.BadParameter(
            "GPU execution checks require a live diagnosis.", param_hint="--verify-gpu"
        )
    if verified and snapshot is None and not verify_gpu:
        raise typer.BadParameter(
            "Pass --verify-gpu to consent to live GPU correctness checks, "
            "or pass --manifest to evaluate saved evidence.",
            param_hint="--profile"
            if workload.require_verified_gpu
            else "--require-verified-gpu",
        )
    manifest = generate_manifest(
        _read(snapshot).environment if snapshot is not None else None,
        verify_gpu=verify_gpu,
    )
    manifest.findings.extend(
        evaluate_requirements(
            manifest,
            require_framework=frameworks,
            require_gpu=gpus,
            require_verified_gpu=verified,
        )
    )
    if json_output:
        typer.echo(manifest.model_dump_json(indent=2))
    else:
        console = Console()
        for label, value in report_sections(manifest)[-1][1]:
            console.print(Text(label, style="bold cyan"), Text(value))
    failed = {"incompatible", "probe_failed"}
    if strict:
        failed.update({"warning", "unknown"})
    if any(finding.status in failed for finding in manifest.findings):
        raise typer.Exit(1)


@app.command()
def report(
    format: Annotated[
        ReportFormat, typer.Option(help="Choose the report format.")
    ] = ReportFormat.MARKDOWN,
    output: OutputOption = None,
    snapshot: Annotated[
        Path | None, typer.Option("--manifest", help="Render a saved manifest.")
    ] = None,
) -> None:
    """Generate a local JSON, Markdown or offline HTML report."""
    _emit(
        generate_report(_read(snapshot) if snapshot is not None else None, format),
        output,
    )


@manifest_app.command("export")
def export_manifest(
    output: OutputOption = None, verify_gpu: VerifyOption = False
) -> None:
    """Capture a versioned environment manifest as JSON."""
    _emit(
        generate_manifest(verify_gpu=verify_gpu).model_dump_json(indent=2) + "\n",
        output,
    )


@manifest_app.command("compare")
def compare(before: Path, after: Path) -> None:
    """Compare two manifests and print stable changes as JSON."""
    changes = compare_manifests(_read(before), _read(after))
    typer.echo(
        json.dumps([change.model_dump(mode="json") for change in changes], indent=2)
    )


@app.command()
def benchmark(
    yes: Annotated[
        bool, typer.Option("--yes", help="Consent to running a GPU workload.")
    ] = False,
    size: Annotated[
        int, typer.Option(min=128, max=1024, help="Square matrix dimension.")
    ] = 512,
    iterations: Annotated[
        int, typer.Option(min=1, max=30, help="Timed matrix multiplications.")
    ] = 10,
    device: Annotated[
        int, typer.Option(min=0, help="PyTorch-visible CUDA device index.")
    ] = 0,
    json_output: JSONOption = False,
) -> None:
    """Run an opt-in FP32 matrix multiplication microbenchmark."""
    if not yes:
        raise typer.BadParameter(
            "Pass --yes to consent to a bounded GPU workload.", param_hint="--yes"
        )
    result = run_benchmark(consent=yes, size=size, iterations=iterations, device=device)
    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        console = Console()
        if result.issue:
            console.print(Text(result.issue))
        else:
            console.print(
                f"{size} × {size} FP32 matmul on CUDA device {device}, {iterations} iterations. "
                f"{result.mean_ms:.3f} GPU ms/iteration, {result.wall_mean_ms:.3f} wall ms/iteration, "
                f"{result.gflops:.2f} GFLOP/s. "
                "Synthetic workload only."
            )
    if result.status != "completed":
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
