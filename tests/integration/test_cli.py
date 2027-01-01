import json
from unittest.mock import Mock

import pytest
from rich.text import Text
from typer.testing import CliRunner

from accelspec import (
    cli,
    evaluate_requirements,
    generate_manifest,
    load_manifest,
    manifests,
)
from accelspec.schemas import FrameworkInfo, Manifest

runner = CliRunner()


@pytest.fixture(autouse=True)
def use_mock_diagnosis(monkeypatch, snapshot):
    monkeypatch.setattr(cli, "run_diagnosis", lambda **_: snapshot)
    monkeypatch.setattr(manifests, "diagnose", lambda **_: snapshot)


@pytest.mark.parametrize("option", ["--help", "--version", "version"])
def test_global_entry_points(option):
    assert runner.invoke(cli.app, [option]).exit_code == 0


def test_diagnose_readable_and_json():
    result = runner.invoke(cli.app, ["diagnose"])
    assert result.exit_code == 0 and "Example GPU" in result.stdout
    result = runner.invoke(cli.app, ["diagnose", "--json"])
    assert result.exit_code == 0 and not result.stderr
    assert (
        json.loads(result.stdout)["gpus"]["devices"][0]["compute_capability"] == "8.9"
    )


def test_gpu_execution_is_opt_in(monkeypatch, snapshot):
    requests = []

    def diagnose(*, verify_gpu):
        requests.append(verify_gpu)
        return snapshot

    monkeypatch.setattr(cli, "run_diagnosis", diagnose)
    assert runner.invoke(cli.app, ["diagnose", "--json"]).exit_code == 0
    assert runner.invoke(cli.app, ["diagnose", "--json", "--verify-gpu"]).exit_code == 0
    assert requests == [False, True]
    result = runner.invoke(
        cli.app, ["validate", "--manifest", "saved.json", "--verify-gpu"]
    )
    assert result.exit_code == 2


def test_validation_exit_codes(snapshot):
    assert runner.invoke(cli.app, ["validate"]).exit_code == 0
    assert runner.invoke(cli.app, ["validate", "--strict"]).exit_code == 1
    snapshot.frameworks = [
        FrameworkInfo(
            name="pytorch",
            status="probed",
            imported=True,
            gpu_available=True,
            gpu_execution="failed",
        )
    ]
    result = runner.invoke(cli.app, ["validate", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["findings"][2]["status"] == "incompatible"


def test_workload_validation_json_and_strict(snapshot, monkeypatch):
    snapshot.frameworks.append(FrameworkInfo(name="warp", status="not_installed"))
    diagnose = Mock(return_value=snapshot)
    monkeypatch.setattr(manifests, "diagnose", diagnose)
    baseline = runner.invoke(cli.app, ["validate", "--json"])
    assert baseline.exit_code == 0
    assert Manifest.model_validate_json(baseline.stdout) == generate_manifest(snapshot)
    args = [
        "validate",
        "--json",
        "--require-gpu",
        "pytorch",
        "--require-gpu",
        "pytorch",
    ]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0 and result.stderr == ""
    manifest = Manifest.model_validate_json(result.stdout)
    assert (
        manifest.findings[:-1] == Manifest.model_validate_json(baseline.stdout).findings
    )
    assert manifest.findings[-1].rule == "requirement.gpu"
    assert runner.invoke(cli.app, [*args, "--strict"]).exit_code == 1
    result = runner.invoke(
        cli.app,
        [*args, "--require-framework", "pytorch", "--require-framework", "warp"],
    )
    assert result.exit_code == 1 and result.stderr == ""
    assert [item["status"] for item in json.loads(result.stdout)["findings"][-3:]] == [
        "compatible",
        "incompatible",
        "compatible",
    ]
    assert all(call.kwargs == {"verify_gpu": False} for call in diagnose.call_args_list)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--require-framework", "torch"], "Unknown framework"),
        (["--require-gpu", "PyTorch"], "Unknown framework"),
        (["--require-verified-gpu", "tensorflow"], "unsupported"),
        (["--require-verified-gpu", "jax", "--verify-gpu"], "unsupported"),
        (["--require-verified-gpu", "pytorch"], "consent"),
        (["--manifest", "saved.json", "--verify-gpu"], "GPU execution checks"),
    ],
)
def test_invalid_workload_validation_stops_before_diagnosis(monkeypatch, args, message):
    diagnose = Mock()
    monkeypatch.setattr(manifests, "diagnose", diagnose)
    result = runner.invoke(cli.app, ["validate", "--json", *args])
    assert result.exit_code == 2 and result.stdout == ""
    assert message in result.stderr
    diagnose.assert_not_called()


def test_verified_gpu_live_validation_passes_explicit_consent(snapshot, monkeypatch):
    snapshot.frameworks[0].gpu_execution = "passed"
    diagnose = Mock(return_value=snapshot)
    monkeypatch.setattr(manifests, "diagnose", diagnose)
    result = runner.invoke(
        cli.app, ["validate", "--require-verified-gpu", "pytorch", "--verify-gpu"]
    )
    diagnose.assert_called_once_with(verify_gpu=True)
    assert result.exit_code == 0
    assert "passed a GPU correctness check" in result.stdout


@pytest.mark.parametrize(
    ("schema", "execution", "status"),
    [("1.0", None, 1), ("1.1", None, 1), ("1.1", "failed", 1), ("1.1", "passed", 0)],
)
def test_saved_workload_validation_reads_recorded_evidence(
    snapshot, tmp_path, monkeypatch, schema, execution, status
):
    diagnose = Mock()
    monkeypatch.setattr(manifests, "diagnose", diagnose)
    snapshot.schema_version = schema
    snapshot.frameworks[0].gpu_execution = execution
    manifest = generate_manifest(snapshot)
    manifest.schema_version = schema
    data = manifest.model_dump(mode="json")
    # Older manifests can omit the execution field entirely.
    if schema == "1.0":
        del data["environment"]["frameworks"][0]["gpu_execution"]
    data["findings"] = []
    path = tmp_path / "environment.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    result = runner.invoke(
        cli.app,
        [
            "validate",
            "--manifest",
            str(path),
            "--require-verified-gpu",
            "pytorch",
            "--json",
        ],
    )
    assert result.exit_code == status and result.stderr == ""
    [finding] = evaluate_requirements(
        load_manifest(path), require_verified_gpu=["pytorch"]
    )
    assert Manifest.model_validate_json(result.stdout).findings[-1] == finding
    diagnose.assert_not_called()


def test_profile_and_flags_merge_in_stable_order(tmp_path, snapshot, monkeypatch):
    path = tmp_path / "profile.toml"
    path.write_text(
        'schema_version = "1.0"\n'
        'require_framework = ["warp", "pytorch", "pytorch"]\n'
        'require_gpu = ["pytorch"]\n',
        encoding="utf-8",
    )
    snapshot.frameworks.append(
        FrameworkInfo(name="warp", status="probed", imported=True, gpu_available=True)
    )
    diagnose = Mock(return_value=snapshot)
    monkeypatch.setattr(manifests, "diagnose", diagnose)
    args = [
        "validate",
        "--profile",
        str(path),
        "--require-framework",
        "warp",
        "--require-gpu",
        "warp",
        "--require-gpu",
        "pytorch",
        "--json",
    ]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0 and result.stderr == ""
    expected = [
        ("requirement.framework", "pytorch"),
        ("requirement.framework", "warp"),
        ("requirement.gpu", "pytorch"),
        ("requirement.gpu", "warp"),
    ]
    findings = Manifest.model_validate_json(result.stdout).findings
    assert [
        (finding.rule, finding.subject)
        for finding in findings
        if finding.rule.startswith("requirement.")
    ] == expected
    assert runner.invoke(cli.app, [*args, "--strict"]).exit_code == 1
    assert all(call.kwargs == {"verify_gpu": False} for call in diagnose.call_args_list)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], 2),
        (["--verify-gpu"], 0),
    ],
)
def test_live_verified_profile_requires_consent(
    tmp_path, snapshot, monkeypatch, arguments, expected
):
    path = tmp_path / "profile.toml"
    path.write_text(
        'schema_version = "1.0"\nrequire_verified_gpu = ["pytorch"]\n',
        encoding="utf-8",
    )
    snapshot.frameworks[0].gpu_execution = "passed"
    diagnose = Mock(return_value=snapshot)
    monkeypatch.setattr(manifests, "diagnose", diagnose)
    result = runner.invoke(
        cli.app, ["validate", "--profile", str(path), "--json", *arguments], color=True
    )
    assert result.exit_code == expected
    if expected == 0:
        diagnose.assert_called_once_with(verify_gpu=True)
        assert (
            Manifest.model_validate_json(result.stdout).findings[-1].status
            == "compatible"
        )
    else:
        diagnose.assert_not_called()
        assert (
            result.stdout == ""
            and "--verify-gpu" in Text.from_ansi(result.stderr).plain
        )


@pytest.mark.parametrize(("execution", "expected"), [("passed", 0), (None, 1)])
def test_saved_profile_uses_recorded_evidence(
    tmp_path, snapshot, monkeypatch, execution, expected
):
    path = tmp_path / "profile.toml"
    path.write_text(
        'schema_version = "1.0"\nrequire_verified_gpu = ["pytorch"]\n',
        encoding="utf-8",
    )
    snapshot.frameworks[0].gpu_execution = execution
    saved = tmp_path / "manifest.json"
    saved.write_text(generate_manifest(snapshot).model_dump_json(), encoding="utf-8")
    diagnose = Mock()
    monkeypatch.setattr(manifests, "diagnose", diagnose)
    args = ["validate", "--profile", str(path), "--manifest", str(saved), "--json"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == expected and result.stderr == ""
    finding = Manifest.model_validate_json(result.stdout).findings[-1]
    assert finding.rule == "requirement.verified_gpu"
    assert finding.evidence["gpu_execution"] == execution
    assert runner.invoke(cli.app, [*args, "--verify-gpu"]).exit_code == 2
    diagnose.assert_not_called()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "regular file"),
        ('schema_version = "1.0"\nverify_gpu = true', "Unknown workload profile field"),
        ('schema_version = "1.0"\nrequire_verified_gpu = ["jax"]', "unsupported"),
    ],
)
def test_reject_invalid_profile_before_probing(tmp_path, monkeypatch, content, message):
    path = tmp_path / "invalid.toml"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    diagnose = Mock()
    monkeypatch.setattr(manifests, "diagnose", diagnose)
    result = runner.invoke(
        cli.app,
        ["validate", "--profile", str(path), "--verify-gpu", "--json"],
        color=True,
    )
    assert result.exit_code == 2 and result.stdout == ""
    error = Text.from_ansi(result.stderr).plain
    assert "--profile" in error and message in error
    diagnose.assert_not_called()


def test_export_compare_report_and_input_errors(tmp_path):
    path = tmp_path / "environment.json"
    assert (
        runner.invoke(cli.app, ["manifest", "export", "-o", str(path)]).exit_code == 0
    )
    assert (
        runner.invoke(cli.app, ["manifest", "export", "-o", str(path)]).exit_code == 2
    )
    result = runner.invoke(cli.app, ["manifest", "compare", str(path), str(path)])
    assert result.exit_code == 0 and json.loads(result.stdout) == []
    result = runner.invoke(
        cli.app, ["report", "--manifest", str(path), "--format", "html"]
    )
    assert result.exit_code == 0 and result.stdout.startswith("<!doctype html>")
    path.write_text("invalid", encoding="utf-8")
    assert runner.invoke(cli.app, ["report", "--manifest", str(path)]).exit_code == 2
    assert runner.invoke(cli.app, ["report", "--format", "pdf"]).exit_code == 2


def test_benchmark_consent_and_missing_framework(monkeypatch):
    from accelspec import benchmarks

    def missing(_):
        raise benchmarks.metadata.PackageNotFoundError

    monkeypatch.setattr(benchmarks.metadata, "version", missing)
    assert runner.invoke(cli.app, ["benchmark"]).exit_code == 2
    assert (
        runner.invoke(cli.app, ["benchmark", "--yes", "--size", "2048"]).exit_code == 2
    )
    result = runner.invoke(cli.app, ["benchmark", "--yes", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["status"] == "unavailable"
