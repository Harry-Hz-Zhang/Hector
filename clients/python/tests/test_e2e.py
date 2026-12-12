"""启动真实 hectord 的端到端用例（fixture 见 conftest.py）。"""

import subprocess
import sys
from pathlib import Path

import grpc
import pytest

from hector_client import HectorClient, hector_pb2

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo.py"


def test_e2e_list_databases_empty(hectord):
    with HectorClient(hectord) as client:
        assert client.list_databases() == []


def test_e2e_demo_runs(hectord):
    result = subprocess.run(
        [sys.executable, str(DEMO), "--address", hectord],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "demo finished" in result.stdout
    with HectorClient(hectord) as client:
        assert client.list_databases() == []


def test_e2e_errors_surface_as_rpc_error(hectord):
    with HectorClient(hectord) as client:
        with pytest.raises(grpc.RpcError) as excinfo:
            client.list_tables("no_such_db")
    assert excinfo.value.code() == grpc.StatusCode.NOT_FOUND


def test_e2e_upsert_snapshot_drop_table(hectord):
    schema = hector_pb2.TableSchema(name="docs")
    emb = schema.columns.add(name="emb").dense
    emb.dim = 1
    emb.metric = hector_pb2.METRIC_L2
    row = hector_pb2.Row(primary_key="a")
    row.fields["emb"].dense.values.append(1.0)
    with HectorClient(hectord) as client:
        client.create_database("db")
        client.create_table("db", schema)
        assert client.insert("db", "docs", [row]) == 1
        row.fields["emb"].dense.values[0] = 2.0
        assert client.upsert("db", "docs", [row]) == 1
        assert list(client.get("db", "docs", ["a"]).rows) == [row]
        assert client.create_snapshot() == client.get_stats("db", "docs").last_lsn
        client.drop_table("db", "docs")
        assert client.list_tables("db") == []
