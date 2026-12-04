#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

parser = argparse.ArgumentParser()

parser.add_argument("output", type=Path)
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--tokens", type=int)
parser.add_argument("--seqs", type=int)

args = parser.parse_args()

url = (
    f"http://127.0.0.1:{args.port}"
    "/server_info?config_format=json"
)

opener = build_opener(ProxyHandler({}))

with opener.open(url, timeout=60) as response:
    data = json.load(response)

config = data["vllm_config"]
scheduler = config["scheduler_config"]
cache = config["cache_config"]

scheduler_keys = [
    "max_num_batched_tokens",
    "max_num_scheduled_tokens",
    "max_num_seqs",
    "max_num_active_seqs",
    "enable_chunked_prefill",
    "async_scheduling",
    "policy",
    "long_prefill_token_threshold",
    "prefill_schedule_interval",
    "stream_interval",
]

cache_keys = [
    "block_size",
    "gpu_memory_utilization",
    "cache_dtype",
    "enable_prefix_caching",
    "num_gpu_blocks",
]

result = {
    "source": "vllm_server_info",
    "scheduler_config": {
        k: scheduler[k]
        for k in scheduler_keys
        if k in scheduler
    },
    "cache_config": {
        k: cache[k]
        for k in cache_keys
        if k in cache
    },
}

assert scheduler["max_num_batched_tokens"] > 0
assert scheduler["max_num_seqs"] > 0

if args.tokens is not None:
    assert scheduler["max_num_batched_tokens"] == args.tokens

if args.seqs is not None:
    assert scheduler["max_num_seqs"] == args.seqs

assert cache["enable_prefix_caching"] is False

args.output.write_text(
    json.dumps(result, indent=2) + "\n"
)

print(json.dumps(result, indent=2))
print("SERVER_CONFIG_CAPTURE_OK")
