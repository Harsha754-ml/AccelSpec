from unittest.mock import MagicMock, Mock

import pytest

from accelspec import _worker, frameworks
from accelspec.benchmarks import BenchmarkResult, measure_matmul, run_benchmark
from accelspec.collectors._process import Probe, worker_payload


def test_missing_frameworks_do_not_launch_worker(monkeypatch):
    monkeypatch.setattr(
        frameworks.metadata,
        "version",
        Mock(side_effect=frameworks.metadata.PackageNotFoundError),
    )
    worker = Mock()
    monkeypatch.setattr(frameworks, "run_probe", worker)
    assert {item.status for item in frameworks.detect_frameworks()} == {"not_installed"}
    worker.assert_not_called()


def test_import_failure_has_no_exception_text(monkeypatch):
    monkeypatch.setattr(
        _worker.importlib, "import_module", Mock(side_effect=OSError("secret path"))
    )
    result = _worker.inspect_framework("warp")
    assert result == {
        "status": "probe_failed",
        "imported": False,
        "issue": "Framework import failed.",
    }


def test_worker_payload_and_timeout(monkeypatch):
    monkeypatch.setattr(frameworks.metadata, "version", lambda _: "2.8.0")
    probe = Mock(
        side_effect=[
            Probe(
                stdout='startup logs\nACCELSPEC_RESULT {"status":"probed","imported":true,"gpu_available":false}'
            ),
            Probe(issue="Probe timed out."),
        ]
    )
    monkeypatch.setattr(frameworks, "run_probe", probe)
    result = frameworks.detect_framework("pytorch")
    assert (
        result.imported
        and result.gpu_available is False
        and result.package_version == "2.8.0"
    )
    result = frameworks.detect_framework("pytorch")
    assert result.status == "probe_failed" and result.imported is None


@pytest.mark.parametrize(
    ("framework", "attr"),
    [
        ("pytorch", "cuda.is_available"),
        ("warp", "get_cuda_devices"),
        ("tensorflow", "config.list_physical_devices"),
        ("jax", "local_devices"),
    ],
)
def test_device_probe_failure_keeps_successful_import(monkeypatch, framework, attr):
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    module = Mock()
    module.version.cuda = "12.8"
    target = module
    for piece in attr.split("."):
        target = getattr(target, piece)
    target.side_effect = RuntimeError("details intentionally private")
    monkeypatch.setattr(_worker.importlib, "import_module", lambda _: module)
    result = _worker.inspect_framework(framework)
    assert result["imported"] is True and result["status"] == "probe_failed"
    assert "private" not in str(result)


def test_benchmark_consent_and_bounds():
    with pytest.raises(ValueError, match="consent"):
        run_benchmark(consent=False)
    with pytest.raises(ValueError, match="size"):
        run_benchmark(consent=True, size=4096)


def test_benchmark_worker_warmup_synchronization_and_oom(monkeypatch):
    torch = MagicMock()
    torch.__version__ = "2.11.0"
    torch.version.cuda = "12.8"
    torch.cuda.get_device_name.return_value = "Example GPU"
    torch.cuda.OutOfMemoryError = MemoryError
    torch.cuda.device_count.return_value = 1
    start_event, end_event = Mock(), Mock()
    start_event.elapsed_time.return_value = 3.0
    torch.cuda.Event.side_effect = [start_event, end_event, Mock(), Mock()]
    torch.empty_like.return_value[0, 0].item.return_value = 512
    monkeypatch.setattr(_worker.importlib, "import_module", lambda _: torch)
    result = measure_matmul(512, 3, 0)
    assert result["status"] == "completed"
    assert torch.mm.call_count == 5
    assert torch.cuda.synchronize.call_count == 1
    end_event.synchronize.assert_called_once_with()
    start_event.elapsed_time.assert_called_once_with(end_event)
    assert result["mean_ms"] == 1.0
    assert result["gflops"] == pytest.approx(268.435456)
    torch.ones.side_effect = MemoryError()
    assert measure_matmul(512, 3, 0)["status"] == "out_of_memory"


@pytest.mark.parametrize("output", ["", "ACCELSPEC_RESULT {", "ACCELSPEC_RESULT []"])
def test_worker_rejects_invalid_protocol(output):
    assert worker_payload(Probe(stdout=output)) is None


def test_benchmark_rejects_incomplete_and_nonfinite_results():
    params = {"status": "completed", "size": 512, "iterations": 1, "device": 0}
    with pytest.raises(ValueError, match="requires all measurements"):
        BenchmarkResult.model_validate(params)
    with pytest.raises(ValueError, match="finite"):
        BenchmarkResult.model_validate(
            {**params, "mean_ms": float("inf"), "gflops": 1.0, "wall_mean_ms": 1.0}
        )


def test_benchmark_reports_timeout_in_json(monkeypatch):
    from accelspec import benchmarks

    monkeypatch.setattr(benchmarks.metadata, "version", lambda _: "2.11.0")
    worker = Mock(return_value=Probe(issue="Probe timed out."))
    monkeypatch.setattr(benchmarks, "run_probe", worker)
    outcome = run_benchmark(consent=True)
    assert outcome.status == "failed" and outcome.gflops is None
    assert worker.call_args.kwargs["timeout"] == 25
    assert BenchmarkResult.model_validate_json(outcome.model_dump_json()) == outcome
