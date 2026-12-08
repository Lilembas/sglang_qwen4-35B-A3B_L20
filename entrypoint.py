import os
import shlex
import sys
from pathlib import Path


def text(name, default=""):
    return os.environ.get(name, default).strip()


def integer(name, default, minimum=1):
    raw = text(name)
    try:
        value = int(raw) if raw else default
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def boolean(name, default):
    raw = text(name)
    if not raw:
        return default
    normalized = raw.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


def build_command():
    context_length = integer("SGLANG_CONTEXT_LENGTH", 262144)
    max_total_tokens = integer("SGLANG_MAX_TOTAL_NUM_TOKENS", context_length)
    max_running_requests = integer("SGLANG_MAX_RUNNING_REQUESTS", 8)
    tp_size = integer("SGLANG_TP_SIZE", 1)
    chunked_prefill_size = integer("SGLANG_CHUNKED_PREFILL_SIZE", 2048)
    container_port = integer("SGLANG_CONTAINER_PORT", 30000)
    if container_port > 65535:
        raise ValueError("SGLANG_CONTAINER_PORT must be <= 65535")
    try:
        mem_fraction = float(text("SGLANG_MEM_FRACTION_STATIC") or "0.85")
    except ValueError as exc:
        raise ValueError("SGLANG_MEM_FRACTION_STATIC must be a number") from exc
    if not 0 < mem_fraction < 1:
        raise ValueError("SGLANG_MEM_FRACTION_STATIC must be between 0 and 1")

    served_model_name = text("SGLANG_SERVED_MODEL_NAME", "qwen4-35b-a3b")
    if not served_model_name:
        raise ValueError("SGLANG_SERVED_MODEL_NAME must not be empty")

    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path=/model",
        f"--served-model-name={served_model_name}",
        f"--host={text('SGLANG_LISTEN_HOST', '0.0.0.0')}",
        f"--port={container_port}",
        f"--tp-size={tp_size}",
        f"--attention-backend={text('SGLANG_ATTENTION_BACKEND', 'triton')}",
        f"--linear-attn-prefill-backend={text('SGLANG_LINEAR_ATTN_PREFILL_BACKEND', 'triton')}",
        f"--linear-attn-decode-backend={text('SGLANG_LINEAR_ATTN_DECODE_BACKEND', 'triton')}",
        f"--mamba-ssm-dtype={text('SGLANG_MAMBA_SSM_DTYPE', 'bfloat16')}",
        f"--qsa-indexer-dtype={text('SGLANG_QSA_INDEXER_DTYPE', 'bfloat16')}",
        f"--kv-cache-dtype={text('SGLANG_KV_CACHE_DTYPE', 'bfloat16')}",
        f"--fp4-gemm-backend={text('SGLANG_FP4_GEMM_BACKEND', 'marlin')}",
        f"--mem-fraction-static={mem_fraction:g}",
        f"--context-length={context_length}",
        f"--max-total-tokens={max_total_tokens}",
        f"--max-running-requests={max_running_requests}",
        f"--chunked-prefill-size={chunked_prefill_size}",
        f"--cuda-graph-backend-prefill={text('SGLANG_CUDA_GRAPH_BACKEND_PREFILL', 'disabled')}",
        f"--reasoning-parser={text('SGLANG_REASONING_PARSER', 'qwen4')}",
        f"--tool-call-parser={text('SGLANG_TOOL_CALL_PARSER', 'qwen4')}",
    ]
    flags = (
        ("SGLANG_TRUST_REMOTE_CODE", True, "--trust-remote-code"),
        ("SGLANG_PLE_OFFLOAD_EMBEDDING", True, "--ple-offload-embedding"),
        ("SGLANG_DISABLE_RADIX_CACHE", True, "--disable-radix-cache"),
        ("SGLANG_ENABLE_METRICS", True, "--enable-metrics"),
    )
    for name, default, option in flags:
        if boolean(name, default):
            command.append(option)
    command.append(
        "--allow-local-media-files"
        if boolean("SGLANG_ALLOW_LOCAL_MEDIA_FILES", False)
        else "--no-allow-local-media-files"
    )
    domains = shlex.split(text("SGLANG_ALLOWED_MEDIA_DOMAINS", "media-disabled.invalid"))
    if domains:
        command.append("--allowed-media-domains")
        command.extend(domains)
    command.extend(shlex.split(text("SGLANG_EXTRA_ARGS")))
    return command


def redacted(command):
    result = []
    redact_next = False
    sensitive_suffixes = {"key", "token", "secret", "password"}
    for argument in command:
        if redact_next:
            result.append("<redacted>")
            redact_next = False
            continue
        option = argument.split("=", 1)[0].lower()
        option_name = option.lstrip("-").replace("_", "-")
        sensitive = option_name.split("-")[-1] in sensitive_suffixes
        if option.startswith("--") and sensitive:
            if "=" in argument:
                result.append(option + "=<redacted>")
            else:
                result.append(argument)
                redact_next = True
        else:
            result.append(argument)
    return result


def main():
    try:
        command = build_command()
    except ValueError as exc:
        raise SystemExit(f"Configuration error: {exc}") from exc
    arguments = sys.argv[1:]
    if arguments == ["--print-command"]:
        print(shlex.join(redacted(command)))
        return
    if arguments:
        raise SystemExit("Usage: sglang-l20-entrypoint.py [--print-command]")
    if not Path("/model/config.json").is_file():
        raise SystemExit("Model is missing: /model/config.json")
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
