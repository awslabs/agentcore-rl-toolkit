"""OfficeBenchReward on task configs in the two shapes OfficeBench uses.

Run `python -m pytest tests` from the example's directory.
"""

import openpyxl
import pytest
from reward import OfficeBenchReward

MATCHES = [{"row": "1", "col": "2", "value": "4"}, {"row": "2", "col": "2", "value": "0"}]
CHECKS = {
    "file inside args": {"args": {"file": "data/events.xlsx", "matches": MATCHES}},
    # The shape of tasks 2-48, 3-8, 3-29, 3-30 and 3-32
    "file next to args": {"file": "data/events.xlsx", "args": {"matches": MATCHES}},
}


@pytest.mark.parametrize("check", CHECKS.values(), ids=CHECKS.keys())
@pytest.mark.parametrize(("hours", "expected"), [((4, 0), 1.0), ((3, 0), 0.0)], ids=["correct", "wrong"])
def test_excel_check_reads_the_file(tmp_path, check, hours, expected):
    (tmp_path / "data").mkdir()
    workbook = openpyxl.Workbook()
    for name, value in zip(("Bob", "Tom"), hours, strict=True):
        workbook.active.append([name, value])
    workbook.save(tmp_path / "data/events.xlsx")

    config = [{"function": "evaluate_excel_cell_value", **check}]
    assert OfficeBenchReward()(testbed_dir=str(tmp_path), evaluation_config=config) == expected
