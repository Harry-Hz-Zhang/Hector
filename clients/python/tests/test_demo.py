"""演示失败时只清理本次创建的数据库。"""

import runpy
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("rpc, step", [("create_database", "create database"), ("create_table", "create table")])
def test_demo_failure_reports_step_and_cleans_up(rpc, step, capsys):
    script = Path(__file__).resolve().parents[1] / "examples" / "demo.py"
    with patch("hector_client.HectorClient") as factory:
        client = factory.return_value.__enter__.return_value
        getattr(client, rpc).side_effect = RuntimeError("request failed")
        demo = runpy.run_path(str(script))
        assert demo["main"]([]) == 1

    assert f"demo failed at step '{step}': RuntimeError: request failed" in capsys.readouterr().err
    if rpc == "create_database":
        client.drop_database.assert_not_called()
    else:
        client.drop_database.assert_called_once_with(demo["DATABASE"])
