# Article #3 manual RunPod execution

Deploy one GPU at a time in Secure Cloud, on-demand. Use the console for all infrastructure and billing actions.

| Setting | A100 | H100 |
| --- | --- | --- |
| GPU | One NVIDIA A100 SXM4 80 GB | One NVIDIA H100 SXM 80 GB |
| Container image | Same pinned digest below | Same pinned digest below |
| Container disk | 50 GB | 50 GB |
| Volume disk | 20 GB at /workspace | 20 GB at /workspace |
| Reference compute rate | $2.19/h | $4.39/h |
| Maximum previously approved allocation | 86 min / $3.139 | 83 min / $6.073 |

```text
runpod/vllm-openai@sha256:19abdf19f716c36037fcff14d053951d8c93f3510fb5e5385e5954cb7a0bbc6f
```

Leave the start command blank for the image default. Enable direct SSH if you plan to recover evidence over SSH. Disable Jupyter and terminate-on-exit. Leave the environment empty. Record the actual compute hourly rate and rental start before launch. Monitor elapsed time and the combined $10 compute ceiling manually in the console, including provisioning, transfer and any prior spend. Stop with Ctrl-C when needed to collect partial evidence. The process has no automatic billing cutoff. Stop or terminate the Pod yourself.

## Run from a fresh Pod web terminal

```bash
(
  set -e
  cd /workspace
  mountpoint -q /workspace
  if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
    apt-get update
    apt-get install -y --no-install-recommends git curl ca-certificates
  fi
  git clone --single-branch --branch article3-gpu-economics https://github.com/cengizasmazoglu/llm-inference-perf-lab.git llm-inference-perf-lab-article3
  cd llm-inference-perf-lab-article3
  git rev-parse HEAD
  read -rp 'Actual GPU compute USD/hour: ' ARTICLE3_RATE
  python -m article3.run --gpu a100 --hourly-rate "$ARTICLE3_RATE"
)
```

For H100 use the same verified commit and change `--gpu a100` to `--gpu h100`. For a new campaign on the same Pod use the existing clean checkout and the same cache. The runner verifies writable storage, the actual GPU SKU, memory class, disabled MIG, compute capability, driver, BF16, vLLM 0.33.0 and PyTorch 2.14.0+cu130. It downloads or reuses the pinned Qwen2.5-3B-Instruct model revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`.

The Article #2 server launcher `vllm/scripts/01_serve_baseline.sh` starts C0 (8192/96). Immediately on health readiness, `vllm/scripts/02_bench_random_baseline.sh` executes native `vllm bench serve` for 64 requests at 10 RPS. All 64 must succeed with real output tokens and latency observations. Native engine logs must verify FlashAttention 2 on A100 or 3 on H100. The output shows `SMOKE PASSED` only after both checks. Any initial smoke failure stops the campaign, preserves evidence and exits nonzero. Prometheus starts after this gate. Keep the console open for live progress and errors.

The fixed native CLI uses BF16 weights and KV, TP=1, FCFS and asynchronous scheduling, chunked prefill, max model length 8192, GPU utilization 0.92, prefix caching disabled, streaming chat with random 512 nominal input tokens and 128 expected output tokens, temperature 0, ignore EOS, and unlimited client concurrency. All matched points use the same pinned model/tokenizer, seed, request count and rate. Native CLI exports detailed request timestamps and latencies. The protocol digest authenticates the requested inputs. Planned individual arrival offsets and raw prompt fingerprints are unavailable from the native CLI. Realized send span must be within 2% of the offered rate, and client queue p99 must be at most 10 ms when available.

## Experiment

- Comparison A retains C0. Measure 24 and 32 RPS and up to three adaptive rate probes within 16–108 RPS. Grow by 50% with only passes, reduce by one third with only failures, bisect valid brackets wider than 2 RPS.
- Comparison B tests C1 (4096/96) and C2 (8192/128) at the same two boundary rates selected from C0. If two valid rates are unavailable, use 24 and 32 RPS.
- C3 (8192/256) is conditional on aligned sequence occupancy and waiting pressure with KV headroom and no preemptions, or a matched upper-rate C2 improvement of at least 5% qualified goodput or conversion of a valid C0 failure to a pass.
- C4 (16384 / selected sequence cap) uses the best passing 8192-token parent and its two boundary rates. Require queued intervals, KV headroom, TTFT pressure and at least 5% of iterations above the inclusive 7372-token histogram bucket. The pressure evaluator requires at least 12 aligned healthy samples after discarding the first 20% of the send window. Missing observations or counter resets can make a trigger unobservable.
- Each GPU has one extra C0 rate probe and one tuned-winner rate probe. Bisect wider intervals or grow an all-pass edge by 25%, with ceiling 135 RPS. Screening uses seed 0 and max(512, ceil(20 × RPS)) requests.
- Freeze the common C0 anchor, best C0 and tuning winner, deduplicating equal cells. For each selected cell, run seeds 101, 202 and 303 with max(2048, ceil(60 × RPS)) requests. A valid negative at the frozen target may activate one predefined lower fallback cell with three repetitions.

Every selected formal cell requires three valid repetitions with at least 95% joint request-level attainment of TTFT ≤500 ms and TPOT ≤25 ms and observable absence of sustained queue growth. Cost per million SLO-qualified output tokens uses actual qualifying tokens, full benchmark duration and actual hourly compute rate. Screening reuses a warm server for each configuration; formal measurements use fresh equivalently warmed configuration/seed groups. Missing optional metadata or monitoring does not stop native benchmarks. Raw benchmark results remain available; unobservable queue or dispatch evidence cannot establish confirmed sustainable capacity. Unresolved search boundaries remain visible in the analysis. Nsight is off by default.

## Evidence recovery and analysis

The runner prints the evidence directory under `/workspace/article3-evidence/` and, after success, failure or graceful Ctrl-C, a timestamped archive and checksum under `/workspace/article3-archives/`.

Recover both files to the workstation before terminating. For direct SSH, use the SSH connection details shown by RunPod and copy the two printed files using scp.

```bash
mkdir -p ~/dev/article3-evidence
scp -P <SSH_PORT> <SSH_USER_AND_HOST>:/workspace/article3-archives/<ARCHIVE_NAME>.tar.gz{,.sha256} ~/dev/article3-evidence/
cd ~/dev/article3-evidence
sha256sum -c <ARCHIVE_NAME>.tar.gz.sha256
```

After verification, terminate the Pod in RunPod's console. If you interrupt the run or the archive fails, recover the raw evidence directory before termination. Analyze locally from the Article #3 checkout with `python -m article3.evidence extract ARCHIVE DESTINATION` and `python -m article3.analysis campaign A100_EVIDENCE H100_EVIDENCE --output NEW_DIRECTORY`.

Article #2 source commit is `b1f86c778cc0e4589683a59ea6f5946703abb9f6`. Local automated tests exercise the native shell launchers with a simulated CLI and verify historical goodput. Actual image startup, GPU execution, engine logging, and live telemetry and throughput remain hardware validation tasks.
