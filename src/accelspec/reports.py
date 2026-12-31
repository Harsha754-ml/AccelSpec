"""Render reports using local resources only."""

import re
from enum import StrEnum
from html import escape

from accelspec.manifests import generate_manifest
from accelspec.schemas import FrameworkInfo, Manifest


class ReportFormat(StrEnum):
    JSON = "json"
    MARKDOWN = "markdown"
    HTML = "html"


def _display(value: object) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return str(value)


def _label(value: str) -> str:
    label = value.replace("_", " ").capitalize()
    spellings = {"os": "OS", "ram": "RAM", "gpu": "GPU", "cuda": "CUDA", "nvcc": "nvcc"}
    return " ".join(spellings.get(word.lower(), word) for word in label.split())


def _framework_summary(framework: FrameworkInfo) -> str:
    fields = framework.model_dump(exclude={"name", "status"}, exclude_none=True)
    return " | ".join(
        [
            _label(framework.status),
            *[f"{_label(key)}: {_display(value)}" for key, value in fields.items()],
        ]
    )


def report_sections(manifest: Manifest) -> list[tuple[str, list[tuple[str, str]]]]:
    data = manifest.environment
    sections: list[tuple[str, list[tuple[str, str]]]] = [
        (
            "Environment",
            [
                ("AccelSpec version", data.accelspec_version),
                ("Data schema version", manifest.schema_version),
                ("Rules version", manifest.rules_version),
                *[
                    (_label(key), _display(value))
                    for key, value in data.system.model_dump().items()
                ],
            ],
        ),
        (
            "GPU inventory",
            [
                ("NVIDIA collector", _label(data.gpus.status)),
                *([("Collector note", data.gpus.issue)] if data.gpus.issue else []),
                *[
                    (
                        f"GPU {gpu.index}",
                        f"{gpu.name} | Driver {_display(gpu.driver_version)} | "
                        f"VRAM MiB (total / used) {_display(gpu.vram_total_mib)} / {_display(gpu.vram_used_mib)} | "
                        f"Compute capability {_display(gpu.compute_capability)}",
                    )
                    for gpu in data.gpus.devices
                ],
            ],
        ),
        (
            "CUDA",
            [
                (_label(key), _display(value))
                for key, value in data.cuda.model_dump().items()
            ],
        ),
        (
            "Frameworks",
            [
                (
                    framework.name,
                    _framework_summary(framework),
                )
                for framework in data.frameworks
            ],
        ),
        (
            "Compatibility findings",
            [
                (
                    f"{finding.subject} / {_label(finding.status)}",
                    f"{finding.explanation} Rule {finding.rule}. Evidence: "
                    + ", ".join(
                        f"{key}={_display(value)}"
                        for key, value in finding.evidence.items()
                    )
                    + (
                        f". Next step: {finding.recommendation}"
                        if finding.recommendation
                        else ""
                    ),
                )
                for finding in manifest.findings
            ],
        ),
    ]
    adapters = data.platform_adapters
    if adapters is not None:
        sections.insert(
            2,
            (
                "AMD and Intel display inventory",
                [
                    ("Source", _display(adapters.source)),
                    ("Status", _label(adapters.status)),
                    *([("Collector note", adapters.issue)] if adapters.issue else []),
                    *[
                        (
                            adapter.vendor,
                            f"{_display(adapter.name)} | PCI device ID {_display(adapter.pci_device_id)}",
                        )
                        for adapter in adapters.devices
                    ],
                ],
            ),
        )
    return sections


def _markdown(value: str) -> str:
    return re.sub(r"([\\`*_{}\[\]|~])", r"\\\1", escape(value))


def generate_report(
    manifest: Manifest | None = None, format: ReportFormat | str = ReportFormat.MARKDOWN
) -> str:
    """Render the supplied snapshot, or collect one if omitted."""
    selected = ReportFormat(format)
    snapshot = manifest if manifest is not None else generate_manifest()
    if selected == ReportFormat.JSON:
        return snapshot.model_dump_json(indent=2) + "\n"
    sections = report_sections(snapshot)
    if selected == ReportFormat.MARKDOWN:
        lines = ["# AccelSpec diagnostics", ""]
        for title, rows in sections:
            lines.extend([f"## {title}", ""])
            lines.extend(
                f"- **{_markdown(label)}** — {_markdown(value)}"
                for label, value in rows
            )
            lines.append("")
        return "\n".join(lines)

    panels = []
    for title, rows in sections:
        items = "".join(
            f"<dt>{escape(label)}</dt><dd>{escape(value)}</dd>" for label, value in rows
        )
        panels.append(f"<section><h2>{escape(title)}</h2><dl>{items}</dl></section>")
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
        "<title>AccelSpec diagnostics</title><style>"
        "body{font:1rem/1.55 system-ui,sans-serif;background:#eef2f7;color:#152238;margin:0}"
        "main{max-width:64rem;margin:auto;padding:clamp(1rem,4vw,3rem)}"
        "section{background:white;border:1px solid #cbd5e1;border-radius:.65rem;padding:1rem 1.5rem;margin:1rem 0}"
        "h1,h2{line-height:1.2}h2{color:#17447b}dt{font-weight:650;margin-top:.7rem}"
        "dd{margin:0;overflow-wrap:anywhere}@media print{section{break-inside:avoid}body{background:white}}"
        "</style><main><h1>AccelSpec diagnostics</h1>"
        + "".join(panels)
        + "</main></html>\n"
    )
