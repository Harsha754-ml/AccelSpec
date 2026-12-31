import json

import pytest
from typer.testing import CliRunner

from accelspec import cli, manifests
from accelspec.schemas import FrameworkInfo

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
