# SGLang Qwen4-35B-A3B · NVIDIA L20

用于单张 NVIDIA L20（SM89、46,068 MiB）的独立 Docker 部署。默认运行
`RadixArk/Qwen4-35B-A3B-NVFP4`，API 模型名为 `qwen4-35b-a3b`，上下文为 256K。
不包含 API 网关，也不依赖现有容器网络。

## 固定版本与补丁

- 基线镜像：`lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`，
  默认直接以 digest 固定；基线、版本与摘要标签均可通过构建参数覆盖。
- SGLang：`0.5.24.dev1+gcd1dc28`。
- 模型 revision：`bccb3d957c23761ea00833b7c3912af3de71a805`。
- PR #38144 的 L20 兼容 `fast_topk.cuh`，SHA-256：
  `62051c47f149e999a5ee7a8288b71a289123a7823242cfa88b4e0185836baf67`。
- PR #55617 的 L20 兼容 `interface.py`，SHA-256：
  `0690ceaf0e01f4a37580e72f0d00ecf7efd18b292152680cdca11863c69215d2`。

Dockerfile 在构建时检查 SGLang 版本、两份补丁哈希和启动器语法，检查项可用构建参数调整或
跳过。基础镜像的 NVIDIA 入口保持不变。两个 PR 尚未合入，L20/NVFP4 仍属实验组合；补丁以
完整文件形式保存在 `patches/`，构建时按上述 SHA-256 校验。

## 性能

同一镜像与模型在单张 L20 实测（单流按 `usage.completion_tokens` 计，剔除 TTFT 和启动预热）：

| 场景 | 默认配置 | MTP + 拒绝采样 |
|---|---|---|
| 单流流式 greedy | 104.3 tok/s | 139.8 tok/s |
| 单流非流式 | 101.8 tok/s | 128.2 tok/s |
| 单流采样 | 99.1 tok/s | 102.9–126.3 tok/s |
| 2 并发聚合 | 181.2 tok/s | 181.1 tok/s |
| 4 并发聚合 | 317–323 tok/s | 303.9–316.4 tok/s |
| 8k / 200k prefill | 1,041 ms / 未测 | 1,040 ms / 23,471 ms |

MTP 通过 `SGLANG_EXTRA_ARGS` 开启：

```text
--speculative-algorithm=NEXTN --speculative-num-steps=3 --speculative-eagle-topk=1 --speculative-num-draft-tokens=4 --speculative-use-rejection-sampling
```

## 文件

```text
Dockerfile                 合并双 PR 的离线派生镜像
entrypoint.py             将环境变量转换为 SGLang 启动参数
.dockerignore             排除本地环境文件、模型和离线包
docker-compose.yml        单卡容器、只读模型、资源限制和健康检查
.env.example              全部可调配置及默认值
verify_model.sh           只读模型完整性检查
models/nvfp4.sha256       29 项模型文件 SHA-256
patches/                  两份兼容补丁和 PR55617 GPU 探针
```

模型权重、缓存、`.env` 和镜像 tar 包不放入此目录的版本控制内容中。

## 前置条件

- Linux x86_64、Docker、Compose v2.40+、NVIDIA Container Toolkit。
- 一张空闲 L20；不要在同一 GPU 上并行其他模型。
- 至少 96 GiB 可供容器使用的主机内存，以及足够的镜像、模型和缓存磁盘空间。
- 可访问镜像仓库：基线镜像在构建时**自动拉取**，本地已存在则直接复用。
- 可访问 ModelScope；下载模型需要 Python 3、venv 和 pip，不需要在宿主安装 SGLang。
- 默认 `restart=no`，首次启动和观察期间不自动重启。

## 配置

```bash
cd sglang_qwen4-35B-A3B_L20
cp .env.example .env
chmod 600 .env
```

编辑 `.env` 后，如需在 shell 命令中使用这些值：

```bash
set -a
. ./.env
set +a
```

### 下载固定模型

以下使用独立的 Python 环境，不污染项目或系统 Python。模型目录由
`SGLANG_MODEL_PATH` 指定：

```bash
python3 -m venv "$HOME/.venvs/sglang-model-download"
"$HOME/.venvs/sglang-model-download/bin/python" -m pip install modelscope
"$HOME/.venvs/sglang-model-download/bin/python" - <<'PY'
import os
from modelscope import snapshot_download

snapshot_download(
    "RadixArk/Qwen4-35B-A3B-NVFP4",
    revision="bccb3d957c23761ea00833b7c3912af3de71a805",
    local_dir=os.environ["SGLANG_MODEL_PATH"],
)
PY
```

该 revision 属于 ModelScope，与 Hugging Face 同名仓库的提交不能互换。下载后必须通过
`models/nvfp4.sha256` 校验，不能直接改用其他仓库分支或最新版本。

主要配置项：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `SGLANG_BASE_IMAGE` | 固定 `sha256:a574…` digest | 基线镜像；本地缺失时自动拉取 |
| `SGLANG_BASE_IMAGE_DIGEST` | 固定摘要 | 仅写入镜像标签用于溯源；覆盖基线镜像时同步覆盖或置空 |
| `SGLANG_IMAGE` | `local/sglang-qwen4-35b-a3b:l20-pr38144-pr55617` | 派生镜像标签，与基线镜像区分 |
| `SGLANG_PULL_POLICY` | `missing` | 服务镜像拉取策略：仅在本地缺失时拉取 |
| `SGLANG_BUILD_NETWORK` | `default` | 构建 RUN 步骤网络；离线构建设为 `none` |
| `SGLANG_MODEL_PATH` | `/data/models/Qwen4-35B-A3B-NVFP4` | 宿主模型目录，只读挂载到 `/model` |
| `SGLANG_CACHE_DIR` | `/data/cache/sglang-qwen4` | 可写运行缓存 |
| `SGLANG_SERVED_MODEL_NAME` | `qwen4-35b-a3b` | OpenAI 兼容 API 的模型名 |
| `SGLANG_BIND_IP` | `127.0.0.1` | 宿主发布地址 |
| `SGLANG_HOST_PORT` | `30000` | 宿主端口 |
| `SGLANG_CONTAINER_PORT` | `30000` | 容器端口，健康检查同步使用 |
| `SGLANG_CONTEXT_LENGTH` | `262144` | 单请求上下文上限 |
| `SGLANG_MAX_TOTAL_NUM_TOKENS` | 空 | 共享 token 池；空值跟随上下文长度 |
| `SGLANG_MAX_RUNNING_REQUESTS` | `8` | 调度上限，不代表已验收的并发能力 |
| `SGLANG_MEM_FRACTION_STATIC` | `0.85` | 静态显存比例 |
| `SGLANG_CHUNKED_PREFILL_SIZE` | `2048` | 分块 prefill 大小 |
| `SGLANG_CPUS` | `32` | CPU 核数上限 |
| `SGLANG_MEMORY_LIMIT` / `SGLANG_MEMSWAP_LIMIT` | `96g` / `96g` | 内存及内存加 swap 上限；同值表示不增加 swap |
| `SGLANG_RESTART` | `no` | Docker 重启策略 |
| `SGLANG_ALLOW_LOCAL_MEDIA_FILES` | `false` | 禁止客户端读取容器本地媒体文件 |
| `SGLANG_ALLOWED_MEDIA_DOMAINS` | `media-disabled.invalid` | 默认拒绝远程媒体；改为可信域名白名单后启用 |
| `SGLANG_EXTRA_ARGS` | 空 | 额外 CLI 参数，按 shell 引号规则拆分但不经过 shell 执行 |

注意力、QSA、KV Cache、FP4 GEMM、parser、布尔开关、离线模式、健康检查和日志轮转等
其余配置均在 `.env.example` 中。默认后端参数是已经在 L20 验证的组合；改变
`SGLANG_*_BACKEND`、dtype、量化或 CUDA Graph 参数后，必须重新执行 GPU 和全模型验收。
不要用 `SGLANG_EXTRA_ARGS` 重复覆盖已有环境变量管理的选项。

`SGLANG_MAX_TOTAL_NUM_TOKENS` 是所有请求共享的池，不是每个请求独享 256K。模型单次输出
上限为 32,768 tokens，由请求中的 `max_tokens` 或 `max_completion_tokens` 控制，且输入加
输出不能超过实际上下文。当前 SGLang 版本没有独立的 `--max-req-input-len` 启动参数；
服务生效值应从 `/get_server_info` 读取，不要自行添加该参数。

默认只监听宿主回环地址。确需局域网直连时设置 `SGLANG_BIND_IP=0.0.0.0`，但此部署没有
API 鉴权；开放前必须由管理员限制来源，不能只依赖本机防火墙的默认配置。

SGLang 没有单独的“禁用远程媒体”开关。默认白名单使用 RFC 保留的
`media-disabled.invalid`，使其他 HTTP(S) 域名在发起网络请求前即被拒绝，base64 data URI
不受影响。需要远程图片、视频或音频时，把它改为实际可信域名，多个域名用空格分隔。
**显式留空会允许任意域名，不建议在不可信网络中使用。**

## 校验模型并构建镜像

以下命令由部署人员在目标宿主执行。创建缓存和构建镜像会改变本地状态，但不会自动停止或
替换其他容器：

```bash
install -d -m 0755 "$SGLANG_CACHE_DIR"
bash verify_model.sh "$SGLANG_MODEL_PATH"
docker pull "$SGLANG_BASE_IMAGE"
docker image inspect "$SGLANG_BASE_IMAGE" --format 'ID={{.Id}} Arch={{.Architecture}} RepoDigests={{json .RepoDigests}}'
docker compose config --quiet
docker compose build
```

预期模型检查输出 `MODEL_CHECK_OK files=29 shards=11 weight_bytes=46877915780`，镜像构建
输出 `L20_DUAL_PR_IMAGE_OK`。任一检查失败都停止，不跳过哈希或改用未固定镜像。

默认基线已经通过 digest 固定，本地缺失时由 Docker 自动拉取，上面的 `docker pull` 只是显式
预取。完全离线的环境先用 `docker load -i <包>.tar` 预置基线；若包内没有恢复原 RepoDigests，
把 `SGLANG_BASE_IMAGE` 改为实际导入的本地标签，并保持 `SGLANG_BASE_IMAGE_DIGEST` 记录真实
来源。设置 `SGLANG_BUILD_NETWORK=none` 和 `SGLANG_PULL_POLICY=never` 后再构建、启动。

通过 Compose 构建时，在 `.env` 修改 `SGLANG_BUILD_SGLANG_VERSION`、
`SGLANG_BUILD_FAST_TOPK_SHA256` 和 `SGLANG_BUILD_INTERFACE_SHA256`，置空可跳过对应检查。
直接使用 `docker build` 时，对应参数分别为 `SGLANG_VERSION`、`FAST_TOPK_SHA256` 和
`INTERFACE_SHA256`。更换基线镜像时必须同步调整版本与补丁断言；显式跳过后不再代表已验证
基线。

`local/...` 标签需要通过本 Dockerfile 构建，不能仅修改 `SGLANG_IMAGE` 换用其他镜像。若使用
离线镜像包，包内必须同时包含双补丁和该启动器。

## 启动与验收

在已有同名容器或 GPU 业务的主机上，先另定切换窗口；本包不会自动停止、删除或恢复其他容器。
启动前必须完成上述构建，以下 `--no-build` 防止启动时隐式改变镜像；需要重建时显式执行
`docker compose build`。

```bash
docker compose up -d --no-build
docker compose ps
docker compose logs --tail=100 sglang-qwen4
curl -fsS --max-time 10 "http://127.0.0.1:${SGLANG_HOST_PORT}/health"
curl -fsS --max-time 10 "http://127.0.0.1:${SGLANG_HOST_PORT}/v1/models"
curl -fsS --max-time 10 "http://127.0.0.1:${SGLANG_HOST_PORT}/get_server_info"
```

首次加载、JIT 和 CUDA Graph 捕获可能需要约 30 分钟。健康成功前不要接入业务。基本推理：

```bash
curl -fsS --max-time 120 "http://127.0.0.1:${SGLANG_HOST_PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"只回答OK"}],"max_tokens":32}'
```

修改模型名、绑定地址或端口时，相应调整请求。上线前还应执行补丁探针、文本/思考/工具/图片、
真实业务长上下文及并发验收。PR55617 独立探针可这样运行：

```bash
docker run --rm -i --pull never --gpus all --network=none --ipc=host \
  --entrypoint python3 "$SGLANG_IMAGE" - < patches/probe_pr55617.py
```

预期最后输出 `PR55617_ALL_PROBES_OK`。探针通过不等于业务质量或 SLA 已验收。

## 停止与回滚

```bash
docker compose stop sglang-qwen4
```

恢复原 `.env`、Compose 和镜像后再执行 `docker compose up -d --no-build`。不要删除镜像、
模型或缓存来清理故障现场；回滚锚点与运行参数以本目录记录的版本信息为准。

镜像 ID 应在实际构建后记录，不能沿用其他镜像的 ID 作为新镜像的校验值。
