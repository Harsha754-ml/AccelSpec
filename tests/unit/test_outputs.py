import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from accelspec import (
    compare_manifests,
    generate_manifest,
    generate_report,
    load_manifest,
    validate,
)
from accelspec.schemas import Diagnosis, FrameworkInfo, Manifest, PlatformInventory


@pytest.mark.parametrize(
    ("status", "available", "expected"),
    [
        ("probed", True, "unknown"),
        ("probed", False, "warning"),
        ("probed", None, "unknown"),
        ("not_installed", None, "not_installed"),
        ("probe_failed", None, "probe_failed"),
        ("unsupported", None, "unsupported"),
    ],
)
def test_versioned_framework_outcomes(snapshot, status, available, expected):
    snapshot.frameworks = [
        FrameworkInfo(name="pytorch", status=status, gpu_available=available)
    ]
    findings = validate(snapshot)
    assert findings[1].status == "unknown"
    assert findings[2].status == expected
    assert findings[2].rule and findings[2].explanation and findings[2].evidence


@pytest.mark.parametrize("model", [Diagnosis, Manifest])
def test_json_schema(snapshot, model):
    data = snapshot if model is Diagnosis else generate_manifest(snapshot)
    schema = model.model_json_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    validator.validate(data.model_dump(mode="json"))
    invalid = data.model_dump(mode="json")
    del invalid["schema_version"]
    assert not validator.is_valid(invalid)
    invalid["schema_version"] = "999"
    assert not validator.is_valid(invalid)
    with pytest.raises(ValidationError):
        model.model_validate(invalid)


def test_sensitive_paths_and_credentials_are_redacted(snapshot):
    snapshot.system.python_executable = r"C:\Users\Example Person\venv\python.exe"
    snapshot.gpus.issue = "Could not open /home/private-user/.cache; token=abcd"
    rendered = generate_report(generate_manifest(snapshot), "json")
    for private in ("Example Person", "private-user", "abcd"):
        assert private not in rendered
    assert "[redacted]" in rendered


def test_manifest_comparison_ignores_usage_and_reports_driver_change(snapshot):
    before = generate_manifest(snapshot.model_copy(deep=True))
    snapshot.system.ram_available_bytes = 100
    snapshot.gpus.devices[0].vram_used_mib = 10
    assert not compare_manifests(before, generate_manifest(snapshot))
    snapshot.gpus.devices[0].driver_version = "556.11"
    (change,) = compare_manifests(before, generate_manifest(snapshot))
    assert change.field == "/environment/gpus/devices/0/driver_version"
    assert (change.before, change.after) == ("555.10", "556.11")


def test_reports_are_escaped_and_round_trip(snapshot):
    snapshot.gpus.devices[0].name = '<img src=x onerror="alert(1)">'
    manifest = generate_manifest(snapshot)
    html = generate_report(manifest, "html")
    assert "<img" not in html and "&lt;img" in html
    assert "Content-Security-Policy" in html and "Compatibility findings" in html
    markdown = generate_report(manifest, "markdown")
    assert "&lt;img" in markdown
    assert markdown.endswith("\n") and not markdown.endswith("\n\n")
    assert Manifest.model_validate_json(generate_report(manifest, "json")) == manifest


def test_verified_computation_is_distinct_from_device_visibility(snapshot):
    snapshot.frameworks[0].gpu_execution = "passed"
    assert validate(snapshot)[2].status == "compatible"
    snapshot.frameworks[0].gpu_execution = "failed"
    assert validate(snapshot)[2].status == "incompatible"
    snapshot.platform_adapters = PlatformInventory(
        source="windows_display", status="no_devices", devices=[]
    )
    assert validate(snapshot)[-1].rule == "adapters.no_devices"


def test_execution_claim_without_successful_import_cannot_pass(snapshot):
    framework = snapshot.frameworks[0]
    framework.gpu_execution = "passed"
    framework.imported = False
    assert validate(snapshot)[2].status == "unknown"


def test_comparison_tracks_null_versus_missing_and_escapes_pointer(snapshot):
    before = generate_manifest(snapshot)
    after = before.model_copy(deep=True)
    after.findings[0].evidence["a/b~c"] = None
    (change,) = compare_manifests(before, after)
    assert change.field == "/findings/0/evidence/a~1b~0c"
    assert not change.before_present and change.after_present


def test_manifest_reads_legacy_schema_and_rejects_oversized_input(tmp_path, snapshot):
    path = tmp_path / "manifest.json"
    original = generate_manifest(snapshot)
    original.schema_version = "1.0"
    content = original.model_dump(mode="json")
    del content["environment"]["platform_adapters"]
    del content["environment"]["frameworks"][0]["gpu_execution"]
    import json

    path.write_text(json.dumps(content), encoding="utf-8")
    assert load_manifest(path) == original
    path.write_bytes(b" " * 2_000_001)
    with pytest.raises(ValueError, match="2 MB"):
        load_manifest(path)


def test_quoted_credential_is_redacted(snapshot):
    snapshot.gpus.issue = 'Failure: access_token="synthetic secret phrase"; retry'
    report = generate_report(generate_manifest(snapshot), "json")
    assert "synthetic" not in report and "phrase" not in report
