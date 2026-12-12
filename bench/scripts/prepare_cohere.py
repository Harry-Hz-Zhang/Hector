"""将 VectorDBBench 的 cohere_small_100k 转为 Hector 评测用的向量和参考答案。"""

import argparse
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq


SOURCE = "https://assets.zilliz.com/benchmark/cohere_small_100k"
ROWS, DIM, QUERIES, K = 100_000, 768, 1_000, 10


def load_file(directory, name):
    path = directory / f"{name}.parquet"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            download = Path(tmp) / path.name
            with urlopen(f"{SOURCE}/{path.name}") as response, download.open("wb") as out:
                shutil.copyfileobj(response, out)
            pq.read_metadata(download)
            download.replace(path)

    data = pq.ParquetFile(path)
    print(f"{path.name}: rows={data.metadata.num_rows}, columns={data.schema_arrow.names}")
    return data


def write_records(out, matrix):
    # 每一行的前四字节为小端 int32 维度，后接相同宽度的浮点或整数元素。
    count, dim = matrix.shape
    records = np.empty(count, dtype=[("dim", "<i4"), ("data", matrix.dtype, (dim,))])
    records["dim"] = dim
    records["data"] = matrix
    records.tofile(out)


def write_vectors(path, data, count, *, check_ids=False):
    offset = 0
    with path.open("wb") as out:
        for batch in data.iter_batches(batch_size=4096, columns=["id", "emb"]):
            take = min(count - offset, len(batch))
            if check_ids:
                ids = batch.column("id").to_numpy()
                if not np.array_equal(ids, np.arange(offset, offset + take)):
                    raise ValueError("train.id differs from the row number")
            vectors = np.stack(batch.column("emb").to_numpy(zero_copy_only=False)[:take]).astype("<f4", copy=False)
            if vectors.shape != (take, DIM) or not np.isfinite(vectors).all() or not vectors.any(axis=1).all():
                raise ValueError(f"{path.name}: expected finite, nonzero {DIM}-dimensional vectors")
            write_records(out, vectors)
            offset += take
            if offset == count:
                break


def aligned_neighbors(test, neighbors):
    query_ids = test.read(columns=["id"])["id"].to_pylist()
    reference = neighbors.read(columns=["id", "neighbors_id"])
    ids = reference["id"].to_pylist()
    positions = {query_id: i for i, query_id in enumerate(ids)}
    if len(positions) != len(ids) or len(set(query_ids)) != len(query_ids) or set(query_ids) != positions.keys():
        raise ValueError("test and neighbors must have matching, unique query ids")
    rows = reference["neighbors_id"]
    result = np.array([rows[positions[q]].as_py()[:K] for q in query_ids[:QUERIES]])
    if result.shape != (QUERIES, K) or result.min() < 0 or result.max() >= ROWS:
        raise ValueError(f"expected {K} valid neighbors per query")
    return result.astype("<i4")


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    train, test, neighbors = [load_file(directory, name) for name in ("train", "test", "neighbors")]
    if train.metadata.num_rows != ROWS or test.metadata.num_rows < QUERIES:
        raise ValueError(f"expected {ROWS} training vectors and at least {QUERIES} queries")
    answers = aligned_neighbors(test, neighbors)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        write_vectors(stage / "base.fvecs", train, ROWS, check_ids=True)
        write_vectors(stage / "query.fvecs", test, QUERIES)
        with (stage / "neighbors.ivecs").open("wb") as out:
            write_records(out, answers)
        for path in stage.iterdir():
            path.replace(directory / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("datasets/cohere100k"))
    prepare(parser.parse_args().dir)
