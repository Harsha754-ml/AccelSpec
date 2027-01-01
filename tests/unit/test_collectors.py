import subprocess
from unittest.mock import Mock

from accelspec.collectors import _process, cuda, nvidia


def test_multiple_devices_and_unknown_memory():
    result = nvidia.parse_devices(
        '2,Second,555.10,4096,[N/A],7.5\n0, "First, GPU", 555.10, 8192, 0, 8.9'
    )
    assert result.status == "detected"
    assert [(gpu.index, gpu.name, gpu.vram_used_mib) for gpu in result.devices] == [
        (0, "First, GPU", 0),
        (2, "Second", None),
    ]
    assert result.devices[0].compute_capability == "8.9"


def test_malformed_rows_keep_valid_devices():
    assert nvidia.parse_devices("invalid\n").status == "probe_failed"
    result = nvidia.parse_devices("garbage\n0,Example,555.10,8192,12,8.9")
    assert result.issue
    assert len(result.devices) == 1


def test_missing_management_tool(monkeypatch):
    monkeypatch.setattr(nvidia, "find_tool", lambda _: None)
    assert nvidia.discover_nvidia().status == "tool_not_found"


def test_legacy_query_fallback(monkeypatch):
    monkeypatch.setattr(nvidia, "find_tool", lambda _: "nvidia-smi")
    query = Mock(
        side_effect=[
            _process.Probe(issue="bad field", returncode=2),
            _process.Probe(stdout="0,Example,555.10,8192,12", returncode=0),
        ]
    )
    monkeypatch.setattr(nvidia, "run_probe", query)
    result = nvidia.discover_nvidia()
    assert result.status == "detected"
    assert result.devices[0].compute_capability is None
    assert "compute_cap" not in query.call_args.args[0][1]


def test_missing_nvcc_leaves_toolkit_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(cuda, "find_tool", lambda _: None)
    monkeypatch.setattr(cuda, "Path", lambda *parts: tmp_path)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(cuda, "detect_driver_cuda", lambda: "13.5")
    result = cuda.collect_cuda()
    assert result.driver_cuda_support == "13.5"
    assert result.toolkit_version is None
    assert not result.nvcc_detected


def test_nvcc_version_is_independent(monkeypatch, tmp_path):
    monkeypatch.setattr(cuda, "find_nvcc", lambda: (tmp_path / "nvcc", "CUDA_PATH"))
    monkeypatch.setattr(cuda, "detect_driver_cuda", lambda: "13.5")
    monkeypatch.setattr(
        cuda, "run_probe", lambda _: _process.Probe(stdout="release 12.8, V12.8.61")
    )
    result = cuda.collect_cuda()
    assert result.toolkit_version == "12.8"
    assert result.driver_cuda_support == "13.5"


def test_timeout_and_permission_errors_are_safe(monkeypatch):
    for error, message in (
        (subprocess.TimeoutExpired("secret path", 10), "Probe timed out."),
        (PermissionError("secret path"), "Permission denied when starting the probe."),
        (FileNotFoundError("secret path"), "Executable not found."),
    ):
        run = Mock(side_effect=error)
        monkeypatch.setattr(_process.subprocess, "run", run)
        assert _process.run_probe(["tool"]).issue == message
        assert run.call_args.kwargs["timeout"] == 10


def test_no_device_message_and_exit_six_are_distinct(monkeypatch):
    monkeypatch.setattr(nvidia, "find_tool", lambda _: "nvidia-smi")
    mock = Mock(
        side_effect=[
            _process.Probe(
                stdout="No devices were found.\n", issue="exit", returncode=6
            ),
            _process.Probe(issue="query failed", returncode=6),
            _process.Probe(),
        ]
    )
    monkeypatch.setattr(nvidia, "run_probe", mock)
    assert nvidia.discover_nvidia().status == "no_devices"
    assert nvidia.discover_nvidia().status == "probe_failed"
    assert nvidia.discover_nvidia().status == "probe_failed"


def test_tool_discovery_does_not_execute_current_directory_or_script(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", ".")
    (tmp_path / "nvidia-smi.exe").touch()
    (tmp_path / "nvidia-smi.cmd").touch()
    assert _process.find_tool("nvidia-smi") is None


def test_failed_cuda_tool_output_is_not_version_evidence(monkeypatch):
    monkeypatch.setattr(cuda, "find_tool", lambda _: "nvidia-smi")
    monkeypatch.setattr(
        cuda,
        "run_probe",
        lambda _: _process.Probe(stdout="CUDA Version: 99.9", issue="failure"),
    )
    assert cuda.detect_driver_cuda() is None


def test_worker_preserves_only_an_enabled_user_site(monkeypatch, tmp_path):
    site_path = str(tmp_path)
    monkeypatch.setattr(_process.site, "getusersitepackages", lambda: site_path)
    monkeypatch.setattr(_process.sys, "path", [*_process.sys.path, site_path])
    monkeypatch.setattr(_process.site, "ENABLE_USER_SITE", True)
    command = _process.worker_command("pytorch")
    assert command[1:4] == ["-I", "-B", "-c"]
    assert command[-2:] == [site_path, "pytorch"]
    monkeypatch.setattr(_process.site, "ENABLE_USER_SITE", False)
    assert _process.worker_command("pytorch")[3:] == [
        "-m",
        "accelspec._worker",
        "pytorch",
    ]
