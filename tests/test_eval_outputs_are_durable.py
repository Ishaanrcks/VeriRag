"""Benchmark outputs must land in the repo, not in a sandbox /tmp that gets cleaned.

eval_modal/run_matrix.py wrote every C1/C2/M0/W0 payload to /tmp/claude-501/matrix and the
per-question records for the final-c2 baseline were lost. These checks keep that from recurring.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PY_FILES = sorted([*REPO.glob("eval_modal/*.py"), *REPO.glob("scripts/**/*.py")])


@pytest.mark.parametrize("path", PY_FILES, ids=lambda p: str(p.relative_to(REPO)))
def test_no_hard_coded_sandbox_tmp_paths(path):
    assert "/tmp/claude" not in path.read_text(), f"{path.name} writes or reads a sandbox /tmp path"


def test_matrix_runs_write_payloads_summaries_and_records_into_the_repo():
    source = (REPO / "eval_modal" / "run_matrix.py").read_text()
    assert re.search(r'"eval_results"\s*/\s*"matrix"', source)
    for name in ("payloads_", "summary_", "records_"):
        assert name in source


@pytest.mark.parametrize("path", ["eval_modal/run_matrix.py", "eval_modal/ablate.py", "scripts/run_mmlongbench_benchmark.py"])
def test_every_record_producer_persists_the_context(path):
    assert "record_context" in (REPO / path).read_text()
