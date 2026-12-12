# Hector

## 构建

### 环境准备

本项目在 Apple Silicon 的 macOS 上开发，需要 CMake 3.28 及以上版本、Ninja 与 Homebrew LLVM（C++20，Clang 与 clang-scan-deps 需同版）。gRPC、protobuf、abseil 使用 Homebrew 安装的版本；clang-format 与 clang-tidy 是必需工具，缺任何一个时配置会直接失败并提示安装命令。

```bash
brew install cmake ninja grpc clang-format llvm
```

Homebrew 的 llvm 是 keg-only，clang-tidy 不在 PATH 中，CMake 会自动到 `/opt/homebrew/opt/llvm/bin` 查找；也可以用 `-DHECTOR_CLANG_TIDY_EXE=<路径>` 显式指定。GoogleTest `v1.17.0`、Google Benchmark `v1.9.4`、spdlog `v1.15.3` 由 FetchContent 在第一次配置时下载，因此第一次配置需要联网。

### 预设

| 预设 | 构建目录 | 说明 |
| --- | --- | --- |
| `debug` | `build/debug` | Debug，开启 ASan 与 UBSan，导出 `compile_commands.json` |
| `release` | `build/release` | Release（`-O3`） |
| `tsan` | `build/tsan` | RelWithDebInfo，开启 TSan，只构建 `hector_tests` 并只运行名字含 `Concurrent` 的用例 |

```bash
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

构建完成后，`build/debug/` 下会生成 `hectord`、`hector_tests`、`hector_distance_tests`、`hector_server_tests` 与 `hector_bench`。

### 模块与独立测试

三个预设都使用 `/opt/homebrew/opt/llvm/bin/clang++`。首次从 Apple Clang 切换时用 `cmake --fresh --preset debug` 重新配置，对 release、tsan 执行同样操作。CLion 选择对应预设，重新加载 CMake 项目。

| 模块 | 实现目录 | 直接使用的项目模块 |
| --- | --- | --- |
| `hector.common` | `src/common` | 无 |
| `hector.distance` | `src/distance` | common |
| `hector.index` | `src/index` | common、distance |
| `hector.storage` | `src/storage` | common |
| `hector.core` | `src/core` | common、distance、index、storage |

在包目录的 `.cppm` 中查阅接口，在同目录的 `_impl.cpp` 中修改实现。调用方显式导入所用模块。服务库在普通头文件中包含生成消息和引擎接口。修改 NEON 内核后可独立构建距离测试，无需编译服务和引擎。

```bash
cmake --build --preset debug --target hector_distance_tests
ctest --preset debug -R 'DistanceKernelTest|MetricTest' --no-tests=error
```

### 质量检查

格式检查与静态检查既是构建目标，也注册成了 CTest 用例：

```bash
cmake --build --preset debug --target hector_format_check   # clang-format --dry-run --Werror
cmake --build --preset debug --target hector_tidy_check     # clang-tidy，基于 build/debug/compile_commands.json
ctest --preset debug -R 'FormatTest|TidyTest' --output-on-failure
```

### CMake 选项

| 选项 | 默认 | 说明 |
| --- | --- | --- |
| `HECTOR_ENABLE_ASAN_UBSAN` | OFF（`debug` 预设为 ON） | 给 Hector 目标加 `-fsanitize=address,undefined` |
| `HECTOR_ENABLE_TSAN` | OFF（`tsan` 预设为 ON） | 给 Hector 目标加 `-fsanitize=thread`；与上一项互斥 |
| `HECTOR_CLANG_FORMAT_EXE` | 自动查找 | clang-format 路径 |
| `HECTOR_CLANG_TIDY_EXE` | 自动查找 | clang-tidy 路径 |
| `HECTOR_LAYERING_SELFTEST` | OFF | 仅供分层检查的自测使用，平时不要打开 |

## 性能基准

`hector_bench` 比较标量（`kernel:0`）、编译器自动向量化（`kernel:1`）与手写 NEON（`kernel:2`）三种写法。`BM_DistanceKernel` 测量一次距离计算的耗时，`BM_FlatSearch` 测量 FlatIndex 按 L2 距离检索前 10 个结果的耗时。

正式测量前先提交被测代码，接通电源并关闭其他重负载程序。在 Hector 仓库根目录执行以下命令，使用五次重复运行的中位数比较耗时。debug 预设带 ASan/UBSan，数字无效。

```bash
cmake --preset release && cmake --build --preset release --target hector_bench
mkdir -p bench/results
build/release/hector_bench --benchmark_repetitions=5 \
  --benchmark_report_aggregates_only=true \
  --benchmark_out=bench/results/local.json --benchmark_out_format=json
```

## HNSW 评测

`hector_eval` 可单独构建。以下命令生成聚类样本，计算精确答案，比较两档搜索宽度与精确扫描。每次实验使用新目录，已有 CSV 会追加数据。

```bash
cmake --preset release && cmake --build --preset release --target hector_eval hector_eval_tests
bin=build/release/hector_eval
mkdir -p datasets
sample=$(mktemp -d datasets/synth.XXXXXX)
"$bin" synth --out "$sample"
"$bin" gt --base "$sample/base.fvecs" --query "$sample/query.fvecs" --out "$sample/gt.ivecs" --k 100
"$bin" check --gt "$sample/gt.ivecs" --ref "$sample/gt.ivecs" --k 10
"$bin" run --dataset synth --base "$sample/base.fvecs" --query "$sample/query.fvecs" \
    --gt "$sample/gt.ivecs" --csv "$sample/results.csv" --ef_list 10,64 --flat_baseline
cat "$sample/results.csv"
```

默认使用平方欧氏距离、NEON、M=16、建图宽度 200 和 top 10。检索先预热一遍，再计时三遍，分别取 P50、P99 和吞吐的中位数。

用同一份样本比较 1、2、4、8 线程的表现。每档重新建图，再用相同线程数分摊所有查询。搜索宽度默认 64。单独的 CSV 记录每档的建图秒数、召回率和三遍吞吐中位数。并行插入顺序可能改变图结构，对比吞吐时也要核对召回率。

```bash
"$bin" parallel --dataset synth --base "$sample/base.fvecs" --query "$sample/query.fvecs" \
    --gt "$sample/gt.ivecs" --csv "$sample/parallel.csv" --ef_search 64
cat "$sample/parallel.csv"
```

在同一批查询上比较 FP32、int8 精排 k、2k、4k 和自动档。每种精度按同一种子和顺序用原始向量建图。计时包含查询量化、候选检索与原精度重排。CSV 中的 `index_bytes` 包括图和量化缓存，`raw_bytes` 仅含原浮点列。

```bash
"$bin" quant --dataset synth --base "$sample/base.fvecs" --query "$sample/query.fvecs" \
    --gt "$sample/gt.ivecs" --csv "$sample/quant.csv" --ef_search 64
```

数据准备命令如下。

```bash
bash bench/scripts/fetch_sift1m.sh
bash bench/scripts/fetch_sift1m.sh --verify-only
python3.13 -m venv .venv-bench
.venv-bench/bin/python -m pip install -r bench/scripts/requirements.txt
.venv-bench/bin/python bench/scripts/prepare_cohere.py
```

SIFT1M 的数据位于 `datasets/sift1m/`。用 `--n` 截取前 10000 或 100000 行时，须为相同规模重新计算精确答案。Cohere 的数据位于 `datasets/cohere100k/`，对 `gt` 和 `run` 都传入 `--metric cosine`。用 `check --gt <计算结果> --ref <参考答案> --k 10` 交叉验证全量数据。合成样本只验证流程。

## 快照、量化与倒排索引

写请求在 WAL 刷盘后发布。调用 `CreateSnapshot` 时写入排队，查询继续。返回值为快照覆盖的最后一条 LSN。快照保留原始行号和墓碑，重启时先从存活行重建索引，再回放增量日志。旧版 WAL 可以读取，升级后会写新版日志与快照，回退旧版本前应保留原数据目录备份。图中墓碑超过 20% 时，快照期间重建并切换该图。

稠密列的 `int8_quantization` 默认关闭。开启后，`rerank_candidates=0` 取本路返回数量的两倍，显式指定时至少取本路返回数量。稀疏列选 `SPARSE_INDEX_TYPE_INVERTED` 使用倒排索引，默认 WAND，可指定逐词累加进行对照。参见 [SciFact 混合评测](bench/hybrid/README.md)。

## 运行 hectord

`hectord` 是 Hector 的 gRPC 服务端（协议见 `proto/hector/v1/hector.proto`）。在仓库根目录执行，它会在前台运行，按 Ctrl+C（SIGINT）或发送 SIGTERM 后正常退出，退出码为 0：

```bash
build/debug/hectord --data_dir=./hector_data --listen_address=127.0.0.1:50051
```

启动成功后，stderr 上会打印一行 `hectord listening on 127.0.0.1:50051 data_dir=./hector_data replayed <n> records`。日志全部写到 stderr。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--data_dir` | `./hector_data` | 数据目录，不存在则创建；同一目录同时只能被一个 hectord 使用，否则报 `data_dir is locked` 并以退出码 1 退出 |
| `--listen_address` | `127.0.0.1:50051` | 监听地址；端口写 0 时由系统分配，实际端口打印在启动日志中 |
| `--max_message_bytes` | `4194304` | 收发消息的上限（1048576 到 268435456）；超过上限的请求或响应返回 `RESOURCE_EXHAUSTED` |

端口 50051 被占用时，用 `--listen_address` 换一个端口，并在下文的演示命令里使用同一个地址。安装了 grpcurl 时，可以在另一个终端检查服务是否可用，空数据目录下输出 `{}`：

```bash
grpcurl -plaintext -import-path proto -proto hector/v1/hector.proto 127.0.0.1:50051 hector.v1.HectorService/ListDatabases
```

## Python 演示

演示用 HNSW 索引检索 emb 列，M=16、建图宽度 200、搜索宽度 64。当前服务重启时需要回放预写日志并逐行重建图，建议先用小表演示。

Python 客户端位于 `clients/python/`，包名 `hector_client`，需要 Python 3.14。下面的命令在仓库根目录执行：先创建虚拟环境并安装依赖（需要联网），再生成 gRPC 存根。生成的代码在 `clients/python/hector_client/_gen/`，与 `.venv/` 一样不入库；proto 变化后重新执行 `gen_proto.sh` 即可。

```bash
python3 -m venv clients/python/.venv
clients/python/.venv/bin/pip install -e 'clients/python[dev]'
clients/python/scripts/gen_proto.sh
```

保持上一节的 hectord 在运行，在另一个终端执行演示脚本。它依次演示建库、建表、插入 20 条玩具文档、稠密检索、稀疏检索、混合检索、带筛选的检索、删除、Get、GetStats、删库，最后打印 `demo finished`；任一步失败时以退出码 1 退出：

```bash
clients/python/.venv/bin/python clients/python/examples/demo.py --address 127.0.0.1:50051
```

运行客户端测试。端到端用例会用临时数据目录和系统分配的端口自行启动 hectord，不依赖上面那个进程；hectord 默认取 `build/debug/hectord`，可以用环境变量 `HECTOR_BIN` 指定其他路径，找不到时端到端用例会被跳过：

```bash
clients/python/.venv/bin/python -m pytest clients/python/tests -v
```

在代码中使用客户端：

```python
from hector_client import HectorClient, hector_pb2
from hector_client.bm25 import BM25Encoder

with HectorClient("127.0.0.1:50051") as client:
    print(client.list_databases())
```

`HectorClient` 为每个 RPC 提供同名的 snake_case 方法（如 `create_table`、`search`、`get_stats`），请求与返回使用 `hector_pb2` 中的消息；服务端返回的错误以 `grpc.RpcError` 原样抛出。`insert` 与 `upsert` 会自动分块：每次请求序列化后不超过 `max_message_bytes - 65536` 字节，且不超过 100000 行；`max_message_bytes` 默认 4 MB，应与 hectord 的 `--max_message_bytes` 一致。单行就超过上限时，在发送任何请求之前抛出 `ValueError`。**分块后的多次请求不是一个原子操作**：中途某一块失败时，之前的块已经写入，不会回滚。`BM25Encoder` 把文本编码成稀疏向量，查询向量与文档向量的内积就是 BM25 分数，`vocab_size` 可作为稀疏列的 `max_dim`。
