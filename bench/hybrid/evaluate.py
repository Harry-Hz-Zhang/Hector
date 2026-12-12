"""用本地 BEIR SciFact 数据评测 Hector 的稠密、BM25 和 RRF 检索。"""

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
import uuid
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

from hector_client import HectorClient, hector_pb2 as pb
from hector_client.bm25 import BM25Encoder

DIM = 384
TOP_K = 10
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TABLE = "docs"
TAAT = pb.SPARSE_ALGORITHM_TERM_AT_A_TIME
WAND = pb.SPARSE_ALGORITHM_WAND


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="BEIR SciFact 目录")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--vectors", type=Path, help="按 _id 对齐的预计算向量目录")
    source.add_argument("--model", type=Path, help="BAAI/bge-small-en-v1.5 本地模型目录")
    parser.add_argument("--address", default="127.0.0.1:50051")
    parser.add_argument("--report", type=Path, help="新建 JSON 文件，省略则写标准输出")
    parser.add_argument("--repeats", type=int, help="默认每组至少累计 10000 次调用")
    parser.add_argument("--server-info", type=Path, help="服务端提交号、构建参数与机器信息 JSON")
    args = parser.parse_args(argv)
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")
    return args


def records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            yield str(item["_id"]), item


def read_beir(root):
    docs = {key: (rec.get("title", "") + " " + rec["text"]).strip()
            for key, rec in records(root / "corpus.jsonl")}
    queries = {key: rec["text"] for key, rec in records(root / "queries.jsonl")}
    qrels = defaultdict(dict)
    with (root / "qrels/test.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            doc = row["corpus-id"]
            if doc not in docs:
                raise ValueError(f"unknown corpus ID in test.tsv: {doc}")
            qrels[row["query-id"]][doc] = int(row["score"])
    if not qrels:
        raise ValueError("empty test split")
    return docs, {key: queries[key] for key in qrels}, qrels


def embeddings(args, docs, queries):
    if args.vectors:
        def load(name, texts):
            vectors = {key: rec["vector"] for key, rec in records(args.vectors / name)}
            return [vectors[key] for key in texts]

        base = load("corpus.jsonl", docs)
        query = load("queries.jsonl", queries)
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(str(args.model), local_files_only=True)
        base = model.encode(list(docs.values()), normalize_embeddings=True)
        query = model.encode([QUERY_PREFIX + text for text in queries.values()], normalize_embeddings=True)
    return base, query


def ndcg(ranking, labels):
    def dcg(scores):
        return sum(value / math.log2(i + 2) for i, value in enumerate(scores[:TOP_K]))

    ideal = dcg(sorted(labels.values(), reverse=True))
    return dcg([labels.get(key, 0) for key in ranking]) / ideal if ideal else 0.0


def schema(vocab_size):
    return pb.TableSchema(name=TABLE, columns=[
        pb.ColumnDef(name="emb", dense=pb.DenseVectorColumn(
            dim=DIM, metric=pb.METRIC_COSINE, index_type=pb.DENSE_INDEX_TYPE_HNSW,
            hnsw=pb.HnswParams(m=16, ef_construction=200, seed=42))),
        pb.ColumnDef(name="terms", sparse=pb.SparseVectorColumn(
            max_dim=vocab_size, index_type=pb.SPARSE_INDEX_TYPE_INVERTED)),
    ])


def requests(encoder, text, embedding):
    indices, weights = encoder.encode_query(text)
    dense = pb.SearchRoute(column="emb", dense=pb.DenseVector(values=embedding),
                           ef_search=100, candidate_limit=100)

    def sparse(algorithm, values):
        return pb.SearchRoute(column="terms", sparse_algorithm=algorithm, candidate_limit=100,
                              sparse=pb.SparseVector(indices=indices, values=values))

    wand = sparse(WAND, weights)
    signed = [-v if i % 2 == 0 else v for i, v in enumerate(weights)]
    return {
        "dense": {"routes": [dense]},
        "bm25_taat": {"routes": [sparse(TAAT, weights)]},
        "bm25_wand": {"routes": [wand]},
        "rrf": {"routes": [dense, wand], "fusion": pb.FusionSpec(method=pb.FUSION_METHOD_RRF, rrf_k=60)},
        "signed_taat": {"routes": [sparse(TAAT, signed)]},
        "signed_wand": {"routes": [sparse(WAND, signed)]},
    }


def measure(client, db, plans, qrels, repeats):
    results = {}
    references = {}
    for name in next(iter(plans.values())):
        batch = [plan[name] for plan in plans.values()]
        # 先完整预热。用同一批查询的 TAAT 主键序列核对 WAND，包含同分顺序。
        rankings = []
        for request in batch:
            response = client.search(db, TABLE, top_k=TOP_K, **request)
            rankings.append([hit.primary_key for hit in response.hits])
        if name.endswith("_taat"):
            references[name.removesuffix("_taat")] = rankings
        elif name.endswith("_wand"):
            reference = references[name.removesuffix("_wand")]
            for key, expected, actual in zip(plans, reference, rankings, strict=True):
                if expected != actual:
                    raise ValueError(f"TAAT/WAND mismatch for {name}, query {key}: {expected} != {actual}")

        elapsed = []
        start = time.perf_counter_ns()
        for _ in range(repeats):
            for request in batch:
                before = time.perf_counter_ns()
                client.search(db, TABLE, top_k=TOP_K, **request)
                elapsed.append(time.perf_counter_ns() - before)
        seconds = (time.perf_counter_ns() - start) / 1e9
        elapsed.sort()
        n = len(elapsed)
        metrics = {"calls": n, "qps": n / seconds, "p50_ms": elapsed[(n - 1) // 2] / 1e6}
        if n >= 10000:
            metrics["p99_ms"] = elapsed[(99 * n - 1) // 100] / 1e6
        if not name.startswith("signed_"):
            metrics["ndcg_at_10"] = fmean(ndcg(ids, qrels[key]) for key, ids in zip(plans, rankings, strict=True))
        results[name] = metrics
    return results


def run(client, args):
    docs, queries, qrels = read_beir(args.data)
    base, query = embeddings(args, docs, queries)
    encoder = BM25Encoder().fit(list(docs.values()))
    rows = []
    for key, vector, (indices, weights) in zip(docs, base, encoder.encode_documents(docs.values()), strict=True):
        row = pb.Row(primary_key=key)
        row.fields["emb"].dense.values.extend(vector)
        row.fields["terms"].sparse.CopyFrom(pb.SparseVector(indices=indices, values=weights))
        rows.append(row)
    plans = {key: requests(encoder, queries[key], vector) for key, vector in zip(queries, query, strict=True)}
    repeats = args.repeats or math.ceil(10000 / len(queries))
    report = {
        "data": str(args.data), "split": "test", "documents": len(docs), "queries": len(queries),
        "model": str(args.model) if args.model else None,
        "vectors": str(args.vectors) if args.vectors else None,
        "dim": DIM, "rrf_k": 60, "candidate_limit": 100, "ef_search": 100, "top_k": TOP_K,
        "warmup_passes": 1, "timed_passes": repeats, "timing": "HectorClient.search RPC",
        "client": {"threads": 1, "platform": platform.platform(), "python": platform.python_version(),
                   "grpcio": version("grpcio"), "protobuf": version("protobuf"), "load": os.getloadavg()},
        "server": json.loads(args.server_info.read_text()) if args.server_info else None,
        "command": sys.orig_argv,
    }
    if args.model:
        report["client"]["sentence-transformers"] = version("sentence-transformers")

    db = "hybrid_" + uuid.uuid4().hex
    client.create_database(db)
    try:
        client.create_table(db, schema(encoder.vocab_size))
        if client.insert(db, TABLE, rows) != len(rows):
            raise ValueError("incomplete insert")
        report["results"] = measure(client, db, plans, qrels, repeats)
        report["taat_wand_identical"] = True
    finally:
        client.drop_database(db)
    return report


def main():
    args = parse_args()
    if args.report and args.report.exists():
        raise FileExistsError(args.report)
    with HectorClient(args.address) as client:
        report = run(client, args)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            print(text, file=f)
    else:
        print(text)


if __name__ == "__main__":
    main()
