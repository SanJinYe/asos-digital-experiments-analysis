# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

import nbformat as nbf


NOTEBOOK_PATH = Path("notebooks/asos_digital_experiments_final_zh.ipynb")


def _clean_markdown(text: str) -> str:
    banned = "\u7ed3\u679c" + "\u89e3\u8bfb"
    note = "\u8bf4\u660e"
    text = text.replace(f"**{banned}**：", "")
    text = text.replace(f"**{banned}**:", "")
    text = text.replace(f"{banned}：", "")
    text = text.replace(f"{banned}:", "")
    text = text.replace(f"**{note}**\uff1a", "")
    text = text.replace(f"**{note}**:", "")
    text = text.replace(f"{note}\uff1a", "")
    text = text.replace(f"{note}:", "")
    return text.strip()


def _strip_display_markdown_source(source: str) -> str:
    marker = "display(" + "Markdown("
    if marker not in source:
        return source

    prefix = source[: source.index(marker)].rstrip()
    # Remove helper variables that only feed the Markdown prose cell.
    drop_prefixes = (
        "variant_dist = ",
        "multi_arm = ",
        "quality_flags = ",
        "binary_like_metrics = ",
        "raw_sig = ",
        "bh_sig = ",
        "bonf_sig = ",
        "untestable = ",
        "missing_final = ",
        "msprt_stopped = ",
        "naive_stopped = ",
        "overall_median_saved = ",
        "median_saved_stopped = ",
        "sensitivity_excluded = ",
        "max_rhat = ",
        "min_ess = ",
        "posterior_positive = ",
        "posterior_negative = ",
        "decision_counts = ",
        "ship = ",
        "no_ship = ",
        "continue_n = ",
        "too_small = ",
        "inconclusive = ",
        "not_testable = ",
    )
    kept_lines = []
    for line in prefix.splitlines():
        stripped = line.strip()
        if any(stripped.startswith(prefix) for prefix in drop_prefixes):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines).rstrip()


def main() -> None:
    nb = nbf.read(NOTEBOOK_PATH, as_version=4)
    new_cells = []

    for cell in nb.cells:
        marker = "display(" + "Markdown("
        if cell.cell_type != "code" or marker not in cell.source:
            new_cells.append(cell)
            continue

        markdown_outputs = []
        other_outputs = []
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            markdown = data.get("text/markdown")
            if markdown is not None:
                markdown_text = "".join(markdown) if isinstance(markdown, list) else markdown
                markdown_outputs.append(_clean_markdown(markdown_text))
            else:
                other_outputs.append(output)

        new_source = _strip_display_markdown_source(cell.source)
        if new_source:
            cell.source = new_source
            cell.outputs = other_outputs
            new_cells.append(cell)

        for markdown_text in markdown_outputs:
            new_cells.append(nbf.v4.new_markdown_cell(markdown_text))

    nb.cells = new_cells

    joined_sources = "\n".join(cell.source for cell in nb.cells)
    banned = "\u7ed3\u679c" + "\u89e3\u8bfb"
    marker = "display(" + "Markdown("
    if marker in joined_sources or banned in joined_sources:
        raise RuntimeError("Notebook still contains a banned Markdown-display pattern")

    nbf.write(nb, NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
