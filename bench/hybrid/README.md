# SciFact 混合检索评测

用同一份 BEIR SciFact 测试集比较稠密检索、BM25 和 RRF。同时检查倒排索引采用逐词累加（TAAT）与 WAND 时，前十名主键是否逐项相同。命令在 Hector 仓根执行。建议使用单独的数据目录启动本次编译的服务，避免运行中的业务干扰计时。

## 准备数据和客户端

将 SciFact 解压到 `datasets/scifact/`，其中包含 `corpus.jsonl`、`queries.jsonl`、`qrels/test.tsv`。语料和查询使用 BEIR 的 `_id` 和 `text` 字段。文档的 `title` 与正文用一个空格连接。标注文件使用制表符分隔，列名为 `query-id`、`corpus-id`、`score`。程序仅评测测试标注覆盖的查询。标注中未出现的文档相关度按零计算。

沿用仓根 README 的 Python 3.14 客户端环境和生成存根步骤。用以下命令跑离线夹具。夹具通过真实客户端构造 protobuf 请求，用内存存根返回预设排名。断言只覆盖调用参数、统计和清理行为。

```bash
source clients/python/.venv/bin/activate
export PYTHONPATH="$PWD/clients/python"
python -m pytest -q bench/hybrid
```

## 运行

在单独终端启动支持倒排索引的 Hector 服务。每次评测创建随机命名的库，仅在创建成功后清理该库。中断进程可能留下临时库和日志。

```bash
build/release/hectord --data_dir="$(mktemp -d)" --listen_address=127.0.0.1:50051
```

**本地模型。** 先将 `BAAI/bge-small-en-v1.5` 放入 `datasets/bge-small-en-v1.5/`。脚本使用本地模型，文档直接编码，查询加前缀 `Represent this sentence for searching relevant passages: `，输出 384 维归一化向量。

```bash
python -m pip install -r bench/hybrid/requirements.txt
python bench/hybrid/evaluate.py --data datasets/scifact \
    --model datasets/bge-small-en-v1.5 --report datasets/scifact-rpc.json
```

**预计算向量。** 若已有同一模型、文本拼接和查询前缀生成的向量，准备 `datasets/scifact-vectors/corpus.jsonl` 和 `datasets/scifact-vectors/queries.jsonl`。每行是 JSON 对象，包含字符串 `_id` 与 384 个浮点数的 `vector` 数组。按 ID 与原文对齐，行顺序不限。这条路径无需安装模型推理依赖。先用一次计时检查流程。

```bash
python bench/hybrid/evaluate.py --data datasets/scifact \
    --vectors datasets/scifact-vectors --repeats 1
```

省略 `--report` 时以 JSON 输出到终端。指定文件时只新建，已有文件会报错。正式测量时省略 `--repeats`，并传入 `--server-info <文件>`。该 JSON 对象应记录服务端提交号、编译器与编译参数、依赖版本、硬件、线程配置、负载、模型版本和数据来源。程序会原样附到报告，缺省时 `server` 为 `null`。预计算向量的模型来源由数据提供者确认。

## 读报告

- `dense` 使用余弦 HNSW，M 为 16，建图宽度为 200，搜索宽度为 100。`bm25_taat` 与 `bm25_wand` 使用客户端 BM25Encoder，k1 为 1.2，b 为 0.75。`rrf` 对稠密和 WAND 两路各取最多 100 个候选，以常数 60 融合。按每条测试查询的前十名计算 nDCG@10，再求算术平均。
- `signed_taat` 和 `signed_wand` 将按词号排序的查询权重从第一项开始交替取负，用于验证带符号输入下的排名和吞吐。它们不参与语义质量比较。每组在预热时比较两种稀疏算法的主键序列，出现差异立即报出查询编号与两份排名。
- 客户端单线程先完整预热一次，再循环整组查询，默认每组至少 10000 次计时。报告分别给出不同查询数、重复遍数和调用总数。P50 和 P99 使用 nearest-rank，少于 10000 次不报 P99。QPS 为总调用数除以整组计时秒数。每次延迟从调用 HectorClient.search 到收到响应，包含序列化与网络，不含向量生成、写入和质量计算。进程内算法性能需单独评测。
