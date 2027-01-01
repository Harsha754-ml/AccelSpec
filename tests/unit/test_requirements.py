from typing import cast

import pytest

from accelspec import evaluate_requirements
from accelspec.schemas import FrameworkInfo, FrameworkName


@pytest.mark.parametrize(
    ("observation", "expected"),
    [
        ({"status": "probed", "imported": True}, "compatible"),
        ({"status": "not_installed"}, "incompatible"),
        ({"status": "probe_failed", "imported": False}, "incompatible"),
        ({"status": "probe_failed", "imported": True}, "incompatible"),
        ({"status": "probed", "imported": None}, "incompatible"),
    ],
)
def test_required_framework(snapshot, observation, expected):
    snapshot.frameworks = [FrameworkInfo(name="pytorch", **observation)]
    [finding] = evaluate_requirements(snapshot, require_framework=["pytorch"])
    assert finding.status == expected
    assert finding.evidence["probe_status"] == observation["status"]
    assert (finding.recommendation is None) == (expected == "compatible")


@pytest.mark.parametrize("available", [True, False, None])
def test_required_gpu_checks_visibility(snapshot, available):
    snapshot.frameworks[0].gpu_available = available
    [finding] = evaluate_requirements(snapshot, require_gpu=["pytorch"])
    assert finding.status == ("compatible" if available is True else "incompatible")
    assert finding.evidence["gpu_available"] is available
    assert finding.evidence["gpu_execution"] is None


@pytest.mark.parametrize("framework", ["pytorch", "warp"])
@pytest.mark.parametrize("execution", ["passed", "failed", None])
def test_required_verified_gpu_checks_execution(snapshot, framework, execution):
    snapshot.frameworks[0].name = framework
    snapshot.frameworks[0].gpu_execution = execution
    [finding] = evaluate_requirements(snapshot, require_verified_gpu=[framework])
    assert finding.status == ("compatible" if execution == "passed" else "incompatible")
    assert finding.evidence["gpu_execution"] == execution
    [visible] = evaluate_requirements(snapshot, require_gpu=[framework])
    assert visible.status == "compatible"


def test_verified_gpu_rejects_contradictory_evidence(snapshot):
    snapshot.frameworks[0].gpu_execution = "passed"
    snapshot.frameworks[0].gpu_available = False
    [finding] = evaluate_requirements(snapshot, require_verified_gpu=["pytorch"])
    assert finding.status == "incompatible"


def test_missing_or_duplicate_observations_fail(snapshot):
    snapshot.frameworks *= 2
    findings = evaluate_requirements(snapshot, require_framework=["pytorch", "warp"])
    assert [finding.status for finding in findings] == ["incompatible", "incompatible"]
    assert [finding.evidence["observation_count"] for finding in findings] == [2, 0]


def test_combined_requirements_have_stable_order_and_no_duplicates(snapshot):
    kwargs = {"require_gpu": ["pytorch", "pytorch"], "require_verified_gpu": ["warp"]}
    findings = evaluate_requirements(
        snapshot, require_framework=["warp", "pytorch", "pytorch"], **kwargs
    )
    assert [
        (finding.rule, finding.subject, finding.status) for finding in findings
    ] == [
        ("requirement.framework", "pytorch", "compatible"),
        ("requirement.framework", "warp", "incompatible"),
        ("requirement.gpu", "pytorch", "compatible"),
        ("requirement.verified_gpu", "warp", "incompatible"),
    ]
    assert findings == evaluate_requirements(
        snapshot, require_framework=["pytorch", "warp"], **kwargs
    )
    assert evaluate_requirements(snapshot) == []


def test_invalid_sdk_requirements(snapshot):
    with pytest.raises(ValueError, match="Unknown framework.*torch.*pytorch"):
        evaluate_requirements(
            snapshot, require_framework=[cast(FrameworkName, "torch")]
        )
    with pytest.raises(ValueError, match="unsupported for jax"):
        evaluate_requirements(snapshot, require_verified_gpu=["jax"])
