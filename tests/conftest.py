import pytest

from accelspec.collectors.nvidia import parse_devices
from accelspec.schemas import CUDAInfo, Diagnosis, FrameworkInfo, SystemInfo


@pytest.fixture
def snapshot() -> Diagnosis:
    """Synthetic, hardware-independent Windows fixture."""
    return Diagnosis(
        schema_version="1.0",
        accelspec_version="0.1.0",
        system=SystemInfo(
            os="Windows",
            os_version="10.0",
            architecture="AMD64",
            logical_processors=8,
            ram_total_bytes=16_000_000_000,
            ram_available_bytes=None,
            python_version="3.12.7",
            python_executable="python.exe",
            environment="venv",
        ),
        gpus=parse_devices('0,"Example GPU, Test",555.10,8192,[N/A],8.9'),
        cuda=CUDAInfo(
            driver_cuda_support="12.5",
            toolkit_version=None,
            nvcc_detected=False,
            detection_source=None,
        ),
        frameworks=[
            FrameworkInfo(
                name="pytorch", status="probed", imported=True, gpu_available=True
            )
        ],
    )
