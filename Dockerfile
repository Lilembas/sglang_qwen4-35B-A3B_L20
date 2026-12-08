# 构建参数，均可通过 --build-arg 或 Compose 的 build.args 覆盖：
#   BASE_IMAGE         基线镜像；默认以 digest 固定，本地缺失时由 Docker 自动拉取
#   BASE_IMAGE_DIGEST  基线镜像 digest，仅用于标签溯源；覆盖 BASE_IMAGE 时应同步覆盖或置空
#   SGLANG_VERSION     期望的 sglang 版本；留空表示跳过版本断言
#   FAST_TOPK_SHA256   fast_topk.cuh 的期望 SHA-256；留空表示跳过该文件的摘要校验
#   INTERFACE_SHA256   interface.py 的期望 SHA-256；留空表示跳过该文件的摘要校验
ARG BASE_IMAGE=lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG BASE_IMAGE_DIGEST=sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
ARG SGLANG_VERSION=0.5.24.dev1+gcd1dc28
ARG FAST_TOPK_SHA256=62051c47f149e999a5ee7a8288b71a289123a7823242cfa88b4e0185836baf67
ARG INTERFACE_SHA256=0690ceaf0e01f4a37580e72f0d00ecf7efd18b292152680cdca11863c69215d2
LABEL org.opencontainers.image.title="SGLang Qwen4-35B-A3B for NVIDIA L20" \
      org.opencontainers.image.base.name="${BASE_IMAGE}" \
      org.opencontainers.image.base.digest="${BASE_IMAGE_DIGEST}" \
      io.sglang.l20.patch.fast_topk="${FAST_TOPK_SHA256}" \
      io.sglang.l20.patch.interface="${INTERFACE_SHA256}"
COPY patches/fast_topk.pr38144-l20-compat.cuh /sgl-workspace/sglang/python/sglang/kernels/jit/csrc/elementwise/fast_topk.cuh
COPY patches/interface.pr55617-l20-compat.py /sgl-workspace/sglang/python/sglang/kernels/ops/attention/flash_attn/cute/interface.py
COPY --chmod=0555 entrypoint.py /usr/local/bin/sglang-l20-entrypoint.py
RUN PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import hashlib
import os
from pathlib import Path

import sglang

expected_version = os.environ.get("SGLANG_VERSION", "").strip()
if expected_version:
    assert sglang.__version__ == expected_version, (
        f"unexpected sglang version: {sglang.__version__}",
    )
else:
    print("SGLANG_VERSION is empty: version assertion skipped")

expected = {
    "/sgl-workspace/sglang/python/sglang/kernels/jit/csrc/elementwise/fast_topk.cuh": os.environ.get(
        "FAST_TOPK_SHA256", ""
    ).strip(),
    "/sgl-workspace/sglang/python/sglang/kernels/ops/attention/flash_attn/cute/interface.py": os.environ.get(
        "INTERFACE_SHA256", ""
    ).strip(),
}
for filename, digest in expected.items():
    if not digest:
        print(f"{filename}: digest assertion skipped")
        continue
    actual = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    assert actual == digest, (filename, actual)
launcher = Path("/usr/local/bin/sglang-l20-entrypoint.py")
compile(launcher.read_bytes(), str(launcher), "exec")
print("L20_DUAL_PR_IMAGE_OK")
PY
CMD ["python3", "/usr/local/bin/sglang-l20-entrypoint.py"]
