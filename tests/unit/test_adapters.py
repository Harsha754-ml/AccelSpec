from accelspec.collectors.adapters import _linux_inventory, _windows_inventory


def test_windows_inventory_filters_and_deduplicates_display_heads():
    result = _windows_inventory(
        [
            (r"PCI\VEN_8086&DEV_A78B&SUBSYS_ABCD1234", "Intel UHD", "adapter-a"),
            (r"pci\ven_8086&dev_a78b&subsys_abcd1234", "Intel UHD", "adapter-a"),
            (r"PCI\VEN_1002&DEV_744C", "AMD Radeon", "adapter-b"),
            (r"PCI\VEN_10DE&DEV_0001", "NVIDIA", "adapter-c"),
            (r"ROOT\RDPIDD", "Remote Display", ""),
        ]
    )
    assert result.status == "detected"
    assert [(gpu.vendor, gpu.pci_device_id) for gpu in result.devices] == [
        ("Intel", "a78b"),
        ("AMD", "744c"),
    ]
    assert "ABCD1234" not in result.model_dump_json()
    assert "adapter-a" not in result.model_dump_json()


def test_windows_unidentified_pci_record_is_incomplete():
    result = _windows_inventory([(r"PCI\unrecognized", "Unknown", "")])
    assert result.status == "incomplete" and result.issue


def test_linux_filters_non_display_pci_functions_and_preserves_partial_data(tmp_path):
    def entry(name, pci_class, vendor, device):
        node = tmp_path / name
        node.mkdir()
        for key, value in {
            "class": pci_class,
            "vendor": vendor,
            "device": device,
        }.items():
            (node / key).write_text(value, encoding="ascii")

    entry("01-display", "0x030000", "0x1002", "0x744c")
    entry("02-audio", "0x040300", "0x1002", "0xab30")
    entry("03-display", "0x038000", "0x8086", "0xa78b")
    entry("04-display", "0x030200", "0x8086", "malformed")
    result = _linux_inventory(tmp_path)
    assert result.status == "incomplete"
    assert [(gpu.vendor, gpu.pci_device_id) for gpu in result.devices] == [
        ("AMD", "744c"),
        ("Intel", "a78b"),
        ("Intel", None),
    ]
    assert "01-display" not in result.model_dump_json()
