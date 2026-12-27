"""Deterministic self-contained HTML overlays for label traces."""

from __future__ import annotations

import base64
import html
import io

import numpy as np
from PIL import Image

from .declarations import Declaration, validate_declaration
from .trace import TraceResult


def class_colors(num_classes: int) -> list[tuple[int, int, int]]:
    colors: list[tuple[int, int, int]] = []
    for i in range(max(num_classes, 1)):
        hue = (i * 0.618033988749895) % 1.0
        r = int(255 * (0.5 + 0.5 * np.cos(2 * np.pi * (hue + 0.0))))
        g = int(255 * (0.5 + 0.5 * np.cos(2 * np.pi * (hue + 0.33))))
        b = int(255 * (0.5 + 0.5 * np.cos(2 * np.pi * (hue + 0.67))))
        colors.append((max(20, min(235, r)), max(20, min(235, g)), max(20, min(235, b))))
    return colors


def _png_data_uri(rgb: np.ndarray) -> str:
    image = Image.fromarray(rgb.astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _colorize_source(raw_at_output: np.ndarray, declaration: Declaration, colors: list[tuple[int, int, int]]) -> np.ndarray:
    out = np.full(raw_at_output.shape + (3,), 128, dtype=np.uint8)
    for cls in declaration.classes:
        out[raw_at_output == cls.raw_value] = colors[cls.target_id]
    out[np.isin(raw_at_output, list(declaration.ignored_raw))] = (40, 40, 40)
    return out


def _colorize_processed(trace: TraceResult, declaration: Declaration, colors: list[tuple[int, int, int]]) -> np.ndarray:
    processed = trace.arrays["processed"]
    out = np.full(processed.shape + (3,), (40, 40, 40), dtype=np.uint8)
    for value, result in trace.loss_probe_by_value.items():
        region = processed == value
        if result["loss_error"]:
            out[region] = (220, 30, 30)
        elif result["supervised"] and result["channel"] is not None:
            channel = int(result["channel"])
            if 0 <= channel < len(colors):
                out[region] = colors[channel]
            else:
                out[region] = (220, 30, 30)
        else:
            out[region] = (40, 40, 40)
    return out


def _colorize_eval(trace: TraceResult, declaration: Declaration, colors: list[tuple[int, int, int]]) -> np.ndarray:
    assigned = trace.arrays["eval_assigned"]
    out = np.full(assigned.shape + (3,), (40, 40, 40), dtype=np.uint8)
    out[assigned == -2] = (220, 30, 30)
    for eval_id in range(declaration.num_classes):
        if eval_id < len(colors):
            out[assigned == eval_id] = colors[eval_id]
    return out


def render_overlay_html(
    declaration: Declaration,
    trace_result: TraceResult,
    *,
    title: str | None = None,
    extra_sections: list[tuple[str, str]] | None = None,
) -> str:
    decl = validate_declaration(declaration)
    colors = class_colors(decl.num_classes)
    raw_at_output = trace_result.arrays["raw_at_output"]
    panels = [
        ("Source raw IDs (declared colour)", _colorize_source(raw_at_output, decl, colors)),
        ("Processed target / supervision", _colorize_processed(trace_result, decl, colors)),
        ("Evaluation assignment", _colorize_eval(trace_result, decl, colors)),
    ]
    heading = title or f"MaskRoute trace — {decl.name}"
    escaped_heading = html.escape(str(heading))
    panel_html = []
    for label, rgb in panels:
        uri = _png_data_uri(rgb)
        panel_html.append(
            f'<figure><figcaption>{html.escape(label)}</figcaption>'
            f'<img alt="{html.escape(label)}" src="{uri}" width="192" height="192" '
            'style="image-rendering: pixelated; border: 1px solid #888;"></figure>'
        )

    legend_rows = []
    for cls in decl.classes:
        r, g, b = colors[cls.target_id]
        legend_rows.append(
            f'<tr><td><span class="swatch" style="background: rgb({r},{g},{b})"></span></td>'
            f"<td>{cls.target_id}</td><td>{html.escape(cls.name)}</td><td>{cls.raw_value}</td>"
            f"<td>{cls.target_id}</td><td>{cls.resolved_eval_id()}</td></tr>"
        )
    legend_rows.append(
        '<tr><td><span class="swatch" style="background: rgb(40,40,40)"></span></td>'
        f"<td>ignore</td><td>declared ignored</td><td>{', '.join(str(v) for v in decl.ignored_raw)}</td>"
        f"<td>{decl.ignore_index}</td><td>ignored</td></tr>"
    )
    legend_rows.append(
        '<tr><td><span class="swatch" style="background: rgb(220,30,30)"></span></td>'
        "<td>error</td><td>out-of-range loss target</td><td>—</td><td>—</td><td>dropped/out-of-range</td></tr>"
    )

    matrix_rows = []
    for entry in trace_result.mapping:
        role = entry["role"]
        name = entry["class_name"] if entry["class_name"] is not None else "(ignored)"
        eval_desc = ",".join(str(v) for v in entry["eval_classes"]) if entry["eval_classes"] else "—"
        matrix_rows.append(
            "<tr>"
            f"<td>{role}</td><td>{name}</td><td>{entry['raw_value']}</td>"
            f"<td>{', '.join(str(v) for v in entry['processed_values']) or '—'}</td>"
            f"<td>{', '.join(str(v) for v in entry['loss_supervised_channels']) or '—'}</td>"
            f"<td>{eval_desc}</td><td>{entry['pixels']}</td>"
            "</tr>"
        )

    findings_items = []
    for finding in trace_result.findings:
        findings_items.append(
            f"<li><code>{html.escape(str(finding['code']))}</code>: {html.escape(str(finding['detail']))}</li>"
        )
    if not findings_items:
        findings_items.append("<li class=\"clean\">No findings: pipeline matches the declaration.</li>")

    extra_html = ""
    if extra_sections:
        for section_title, section_body in extra_sections:
            extra_html += f"<section><h2>{html.escape(section_title)}</h2>{section_body}</section>"

    style = """
body { font-family: system-ui, sans-serif; margin: 24px; color: #222; }
.panels { display: flex; gap: 16px; flex-wrap: wrap; }
figure { margin: 0; }
figcaption { font-size: 12px; margin-bottom: 4px; }
table { border-collapse: collapse; margin-top: 8px; font-size: 12px; }
td, th { border: 1px solid #ccc; padding: 3px 6px; text-align: left; }
.swatch { display: inline-block; width: 12px; height: 12px; }
li.clean { color: #0a6b2d; }
code { background: #f2f2f2; padding: 1px 4px; }
"""
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f"<title>{escaped_heading}</title><style>{style}</style></head><body>"
        f"<h1>{escaped_heading}</h1>"
        f"<p>Declaration: <strong>{html.escape(decl.name)}</strong> · classes: {decl.num_classes} · "
        f"ignore_index: {decl.ignore_index} · processed values: {trace_result.processed_values}</p>"
        '<section><h2>Overlays</h2><div class="panels">'
        + "".join(panel_html)
        + "</div></section>"
        "<section><h2>Class legend</h2><table><thead><tr>"
        "<th>colour</th><th>target id</th><th>class</th><th>raw value</th><th>eval target</th><th>eval id</th>"
        "</tr></thead><tbody>" + "".join(legend_rows) + "</tbody></table></section>"
        "<section><h2>Mapping matrix</h2><table><thead><tr>"
        "<th>role</th><th>class</th><th>raw</th><th>processed</th><th>supervised channel(s)</th>"
        "<th>eval class(es)</th><th>pixels</th></tr></thead><tbody>"
        + "".join(matrix_rows)
        + "</tbody></table></section>"
        "<section><h2>Findings</h2><ul>" + "".join(findings_items) + "</ul></section>"
        + extra_html
        + "</body></html>\n"
    )
