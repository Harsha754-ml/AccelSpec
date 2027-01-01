from pathlib import Path

import pytest

from accelspec import WorkloadProfile, load_profile


def test_load_profile(tmp_path):
    file = tmp_path / "workload.toml"
    file.write_text(
        'schema_version = "1.0"\n'
        'require_framework = ["pytorch", "jax"]\n'
        'require_gpu = ["tensorflow", "warp"]\n'
        'require_verified_gpu = ["pytorch", "warp"]\n',
        encoding="utf-8",
    )
    assert load_profile(file) == WorkloadProfile(
        schema_version="1.0",
        require_framework=("pytorch", "jax"),
        require_gpu=("tensorflow", "warp"),
        require_verified_gpu=("pytorch", "warp"),
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("cpu", WorkloadProfile(require_framework=("pytorch",))),
        ("gpu-visibility", WorkloadProfile(require_gpu=("pytorch",))),
        ("gpu-execution", WorkloadProfile(require_verified_gpu=("pytorch",))),
    ],
)
def test_sample_profiles(name, expected):
    root = Path(__file__).resolve().parents[2]
    assert (
        load_profile(root / "examples" / "workload-profiles" / f"{name}.toml")
        == expected
    )


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('require_framework = ["warp"]', "schema_version"),
        ('schema_version = "2.0"', "schema_version"),
        ("schema_version = 1.0", "schema_version"),
        ('schema_version = "1.0"\nverify_gpu = true', "Unknown workload profile field"),
        (
            'schema_version = "1.0"\n[requirements]\nframework = []',
            "Unknown workload profile field",
        ),
        (
            'schema_version = "1.0"\nrequire_framework = "pytorch"',
            "require_framework must be an array",
        ),
        (
            'schema_version = "1.0"\nrequire_gpu = [true, 1]',
            "require_gpu must be an array",
        ),
        (
            'schema_version = "1.0"\nrequire_gpu = [["pytorch"]]',
            "require_gpu must be an array",
        ),
        (
            'schema_version = "1.0"\nrequire_framework = ["torch"]',
            "canonical framework names",
        ),
        (
            'schema_version = "1.0"\nrequire_gpu = ["PyTorch"]',
            "canonical framework names",
        ),
        (
            'schema_version = "1.0"\nrequire_verified_gpu = ["jax"]',
            "unsupported for jax",
        ),
        (
            'schema_version = "1.0"\nrequire_verified_gpu = ["tensorflow"]',
            "unsupported for tensorflow",
        ),
        ('schema_version = "1.0"\nrequire_gpu = [', "valid UTF-8 TOML"),
        (
            'schema_version = "1.0"\nrequire_gpu = []\nrequire_gpu = []',
            "valid UTF-8 TOML",
        ),
        (
            'schema_version = "1.0"\nrequire_gpu = ' + "[" * 2000 + "]" * 2000,
            "valid UTF-8 TOML",
        ),
    ],
)
def test_reject_invalid_profiles(tmp_path, content, message):
    file = tmp_path / "invalid.toml"
    file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_profile(file)


def test_profile_requires_utf8(tmp_path):
    file = tmp_path / "invalid.toml"
    file.write_bytes(b'schema_version = "1.0"\n#\xff')
    with pytest.raises(ValueError, match="valid UTF-8 TOML"):
        load_profile(file)


def test_profile_size_limit_is_in_bytes(tmp_path):
    file = tmp_path / "profile.toml"
    header = b'schema_version = "1.0"\n#'
    limit = 64 * 1024
    data = header.ljust(limit, b"x")
    file.write_bytes(data)
    assert load_profile(file) == WorkloadProfile()
    file.write_bytes(data + b"x")
    with pytest.raises(ValueError, match="64 KiB"):
        load_profile(file)


@pytest.mark.parametrize("missing", [False, True])
def test_profile_requires_a_regular_file(tmp_path, missing):
    path = tmp_path / "missing.toml" if missing else tmp_path
    with pytest.raises(ValueError, match="regular file"):
        load_profile(path)
