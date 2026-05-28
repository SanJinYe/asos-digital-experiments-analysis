# -*- coding: utf-8 -*-
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT_ROOT / "notebooks" / "asos_digital_experiments_final_zh.ipynb"
KERNEL = "asos-digital-experiments-venv"


def main() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            str(NOTEBOOK),
            "--output",
            NOTEBOOK.name,
            "--output-dir",
            str(NOTEBOOK.parent),
            "--ExecutePreprocessor.timeout=3600",
            f"--ExecutePreprocessor.kernel_name={KERNEL}",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "scripts/postprocess_final_notebook_markdown.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
