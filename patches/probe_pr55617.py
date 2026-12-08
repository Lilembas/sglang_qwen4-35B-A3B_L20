import hashlib
import math
from pathlib import Path

import sglang
import torch
from sglang.kernels.ops.attention.flash_attn.cute.interface import (
    flash_attn_varlen_func,
)

EXPECTED_SHA256 = "0690ceaf0e01f4a37580e72f0d00ecf7efd18b292152680cdca11863c69215d2"
INTERFACE = Path(
    "/sgl-workspace/sglang/python/sglang/kernels/ops/attention/flash_attn/cute/interface.py"
)
Q_HEADS = 16
KV_HEADS = 2
HEAD_DIM = 256
K_LENS = [1, 7, 64, 511, 512, 513]
Q_LENS = [1] * len(K_LENS)
MAX_K = max(K_LENS)


def output_tensor(result):
    return result[0] if isinstance(result, tuple) else result


def cu_seqlens(lengths):
    values = [0]
    for length in lengths:
        values.append(values[-1] + length)
    return torch.tensor(values, dtype=torch.int32, device="cuda")


CU_Q = cu_seqlens(Q_LENS)
CU_K = cu_seqlens(K_LENS)
TOTAL_Q = int(CU_Q[-1])
TOTAL_K = int(CU_K[-1])


def make_inputs(seed):
    torch.manual_seed(seed)
    shape_q = (TOTAL_Q, Q_HEADS, HEAD_DIM)
    shape_kv = (TOTAL_K, KV_HEADS, HEAD_DIM)
    q = torch.randn(shape_q, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(shape_kv, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(shape_kv, device="cuda", dtype=torch.bfloat16)
    return q, k, v


def reference(q, k, v):
    outputs = []
    scale = 1.0 / math.sqrt(HEAD_DIM)
    for batch, k_len in enumerate(K_LENS):
        q_start = int(CU_Q[batch])
        q_end = int(CU_Q[batch + 1])
        k_start = int(CU_K[batch])
        k_end = int(CU_K[batch + 1])
        qb = q[q_start:q_end].float()
        kb = k[k_start:k_end].float().repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
        vb = v[k_start:k_end].float().repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        q_len = q_end - q_start
        positions_q = torch.arange(q_len, device="cuda")[:, None]
        positions_k = torch.arange(k_len, device="cuda")[None, :]
        mask = positions_k > positions_q + k_len - q_len
        scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
        outputs.append(torch.einsum("hqk,khd->qhd", probabilities, vb))
    return torch.cat(outputs, dim=0)


def check(actual, expected, label):
    assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    assert torch.isfinite(actual).all(), f"{label}: non-finite output"
    error = (actual.float() - expected).abs().max().item()
    torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.02, msg=label)
    print(f"{label}_OK max_abs_err={error:.8f}", flush=True)


def attention(q, k, v):
    return flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=CU_Q,
        cu_seqlens_k=CU_K,
        max_seqlen_q=1,
        max_seqlen_k=MAX_K,
        causal=True,
    )


actual_sha256 = hashlib.sha256(INTERFACE.read_bytes()).hexdigest()
assert actual_sha256 == EXPECTED_SHA256, actual_sha256
assert torch.cuda.get_device_capability() == (8, 9), torch.cuda.get_device_capability()
print(f"sglang={sglang.__version__} gpu={torch.cuda.get_device_name()}", flush=True)
print(f"interface_sha256={actual_sha256}", flush=True)
print(
    f"shape=q_heads:{Q_HEADS} kv_heads:{KV_HEADS} head_dim:{HEAD_DIM} k_lens:{K_LENS}",
    flush=True,
)

for iteration in range(3):
    q, k, v = make_inputs(1000 + iteration)
    actual = output_tensor(attention(q, k, v)).detach().clone()
    check(actual, reference(q, k, v), f"PR55617_EAGER_{iteration}")

q, k, v = make_inputs(2000)
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for _ in range(2):
        attention(q, k, v)
torch.cuda.current_stream().wait_stream(stream)
torch.cuda.synchronize()

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    graph_output = output_tensor(attention(q, k, v))

for iteration in range(5):
    q_new, k_new, v_new = make_inputs(3000 + iteration)
    q.copy_(q_new)
    k.copy_(k_new)
    v.copy_(v_new)
    graph.replay()
    torch.cuda.synchronize()
    check(
        graph_output.detach().clone(),
        reference(q, k, v),
        f"PR55617_CUDA_GRAPH_REPLAY_{iteration}",
    )

print("PR55617_ALL_PROBES_OK", flush=True)
