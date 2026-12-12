"""用真实 HectorClient 把参数转成 protobuf，替换网络存根，不使用真实数据库。"""

import json
import math
from unittest.mock import Mock

import pytest

import evaluate
from hector_client import HectorClient, hector_pb2 as pb


def test_ndcg_cutoff_and_normalization():
    assert evaluate.ndcg(["b", "a"], {"a": 1}) == pytest.approx(1 / math.log2(3))
    assert evaluate.ndcg(["a"], {"a": 1, "b": 1}) == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert evaluate.ndcg(["x"] * 10 + ["a"], {"a": 1}) == 0
    assert evaluate.ndcg([], {}) == 0


@pytest.fixture
def sample(tmp_path):
    vectors = tmp_path / "vectors"
    vectors.mkdir()
    for name, records in {
        "corpus": [("a", "neuron"), ("b", "disease")],
        "queries": [("unused", "training query"), ("q", "neuron disease")],
    }.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(
            json.dumps({"_id": key, "text": text, "title": "cell" if key == "a" else ""}) + "\n"
            for key, text in records
        ))
        (vectors / f"{name}.jsonl").write_text("".join(
            json.dumps({"_id": key, "vector": [i + 1] + [0] * 383}) + "\n"
            for i, (key, _) in reversed(list(enumerate(records)))
        ))
    (tmp_path / "qrels").mkdir()
    (tmp_path / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\nq\tb\t1\n")
    return evaluate.parse_args(["--data", str(tmp_path), "--vectors", str(vectors), "--repeats", "2"])


@pytest.fixture
def client():
    with HectorClient("127.0.0.1:1") as client:
        client._stub = Mock()
        client._stub.Insert.side_effect = lambda req: pb.InsertResponse(inserted=len(req.rows))
        client._stub.Search.return_value = pb.SearchResponse(
            hits=[pb.SearchHit(primary_key="b"), pb.SearchHit(primary_key="a")]
        )
        yield client


def test_calls_and_report(sample, client):
    report = evaluate.run(client, sample)
    stub = client._stub
    db = stub.CreateDatabase.call_args.args[0].name
    assert db.startswith("hybrid_")
    assert stub.DropDatabase.call_args.args[0].name == db
    schema = stub.CreateTable.call_args.args[0].schema
    assert schema.columns[0].dense.dim == 384
    assert schema.columns[0].dense.metric == pb.METRIC_COSINE
    assert schema.columns[1].sparse.index_type == pb.SPARSE_INDEX_TYPE_INVERTED
    assert schema.columns[1].sparse.max_dim == 3
    rows = stub.Insert.call_args.args[0].rows
    assert [r.primary_key for r in rows] == ["a", "b"]
    assert [r.fields["emb"].dense.values[0] for r in rows] == [1, 2]
    calls = [call.args[0] for call in stub.Search.call_args_list]
    assert len(calls) == 6 * (1 + 2)
    assert all(req.database == db and req.top_k == 10 for req in calls)
    fused = next(req for req in calls if len(req.routes) == 2)
    assert fused.fusion == pb.FusionSpec(method=pb.FUSION_METHOD_RRF, rrf_k=60)
    assert fused.routes[0].dense.values[0] == 2
    assert fused.routes[1].sparse_algorithm == pb.SPARSE_ALGORITHM_WAND
    assert {req.routes[0].sparse_algorithm for req in calls if req.routes[0].HasField("sparse")} == {
        pb.SPARSE_ALGORITHM_TERM_AT_A_TIME, pb.SPARSE_ALGORITHM_WAND
    }
    assert any(-1 in req.routes[0].sparse.values for req in calls)
    assert report["queries"] == 1
    for route in ["dense", "bm25_taat", "bm25_wand", "rrf"]:
        metrics = report["results"][route]
        assert metrics["ndcg_at_10"] == 1
        assert metrics["calls"] == 2
        assert metrics["qps"] > 0
        assert "p99_ms" not in metrics
    assert "ndcg_at_10" not in report["results"]["signed_wand"]
    json.dumps(report, allow_nan=False)


def test_ranking_mismatch_drops_only_created_database(sample, client):
    def search(req):
        ids = ["a", "b"] if req.routes[0].sparse_algorithm == pb.SPARSE_ALGORITHM_WAND else ["b", "a"]
        return pb.SearchResponse(hits=[pb.SearchHit(primary_key=key) for key in ids])

    client._stub.Search.side_effect = search
    with pytest.raises(ValueError, match="TAAT/WAND"):
        evaluate.run(client, sample)
    client._stub.DropDatabase.assert_called_once()


def test_database_collision_never_drops_existing_database(sample, client):
    client._stub.CreateDatabase.side_effect = RuntimeError("exists")
    with pytest.raises(RuntimeError, match="exists"):
        evaluate.run(client, sample)
    client._stub.DropDatabase.assert_not_called()
    client._stub.Insert.assert_not_called()


def test_local_model_prefix_and_normalization(sample, monkeypatch):
    factory = Mock()
    factory.return_value.encode.return_value = [[1] + [0] * 383]
    monkeypatch.setitem(evaluate.sys.modules, "sentence_transformers", Mock(SentenceTransformer=factory))
    sample.model, sample.vectors = sample.data / "model", None
    evaluate.embeddings(sample, {"a": "neuron"}, {"q": "disease"})
    factory.assert_called_once_with(str(sample.model), local_files_only=True)
    calls = factory.return_value.encode.call_args_list
    assert calls[0].args[0] == ["neuron"]
    assert calls[1].args[0] == [evaluate.QUERY_PREFIX + "disease"]
    assert all(call.kwargs["normalize_embeddings"] for call in calls)


def test_report_p99_only_after_minimum_calls():
    class ConstantClient:
        response = pb.SearchResponse(hits=[pb.SearchHit(primary_key="a")])

        def search(self, *args, **kwargs):
            return self.response

    metrics = evaluate.measure(ConstantClient(), "fixture", {"q": {"dense": {}}}, {"q": {"a": 1}}, 10000)
    assert metrics["dense"]["calls"] == 10000
    assert metrics["dense"]["p99_ms"] >= metrics["dense"]["p50_ms"]
