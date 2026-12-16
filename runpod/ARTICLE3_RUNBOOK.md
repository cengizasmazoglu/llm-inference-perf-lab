# Article #3 manual RunPod runbook

The operator deploys, connects, starts the experiment, verifies the evidence, and stops and terminates the Pod in the console. Use one GPU at a time. The commands in this runbook use a local bundle and do not require account credentials on the workstation or Pod.

## Pod settings

| Setting | A100 | H100 |
| --- | --- | --- |
| Dedicated name for campaign 01 | `article3-a100-campaign-01` | `article3-h100-campaign-01` |
| GPU | One `NVIDIA A100-SXM4-80GB` | One `NVIDIA H100 80GB HBM3` |
| Cloud and rental | Secure Cloud, on-demand | Secure Cloud, on-demand |
| Reference compute rate | $2.19/h | $4.39/h |
| Hard allocation at reference rate | 86 min and $3.139 | 83 min and $6.073 |

Use the same Linux amd64 image on both Pods.

```text
runpod/vllm-openai@sha256:19abdf19f716c36037fcff14d053951d8c93f3510fb5e5385e5954cb7a0bbc6f
```

Set the container disk to **50 GB** and a **20 GB persistent volume disk** mounted at `/workspace`. Leave the start command blank for the image default. Enable direct SSH with the registered public key and expose only `22/tcp`. Disable Jupyter and terminate-on-exit, leave the Pod unlocked, and leave the user environment empty.

## Before deploying on the workstation

```bash
cd /home/cengiz/dev/llm-inference-perf-lab-article3
ARTICLE3_RUN=article3-a100-campaign-01
ARTICLE3_LOCAL="$HOME/dev/article3-evidence/$ARTICLE3_RUN"
python -m article3.control prepare --campaign "$ARTICLE3_LOCAL" &&
  (cd "$ARTICLE3_LOCAL" && sha256sum article3.bundle > article3.bundle.sha256)
```

Record the start immediately before clicking **Deploy** so provisioning and image pull are included.

```bash
ARTICLE3_RENTAL_START=$(date +%s)
```

After deployment, use the console's actual GPU compute rate and direct SSH address and port. Retain the printed UTC deadlines and set workstation alarms. For H100 use `--gpu h100`, its corresponding campaign name and directory, and `--prior-cost` with the A100 compute spend recorded from RunPod.

```bash
read -rp 'Actual GPU compute rate in USD/hour ' ARTICLE3_RATE
python -m article3.control manual-env --gpu a100 --name "$ARTICLE3_RUN" \
  --campaign "$ARTICLE3_LOCAL" --rental-start "$ARTICLE3_RENTAL_START" \
  --hourly-rate "$ARTICLE3_RATE"

read -rp 'Direct SSH destination (user@host) ' ARTICLE3_SSH
read -rp 'Mapped SSH port ' ARTICLE3_PORT
scp -P "$ARTICLE3_PORT" "$ARTICLE3_LOCAL"/{article3.bundle,article3.bundle.sha256,session.env} \
  "$ARTICLE3_SSH:/workspace/" && ssh -p "$ARTICLE3_PORT" "$ARTICLE3_SSH"
```

If the environment command reports an expired work window, stop the Pod in the console. For a new dedicated session, use a new name, evidence directory, and billing start time.

## Launch on the Pod

```bash
(
  set -e
  cd /workspace
  mountpoint -q /workspace
  source ./session.env
  test "$(date +%s)" -lt "$WORK_STOP"
  df -h / /workspace

  if ! command -v git >/dev/null || ! command -v python >/dev/null; then
    apt-get update
    apt-get install -y --no-install-recommends git python-is-python3 curl ca-certificates
  fi
  sha256sum -c article3.bundle.sha256
  ARTICLE3_BASE="/workspace/article3/$RUN"
  mkdir -p "$ARTICLE3_BASE"
  git clone -q --branch article3-gpu-economics /workspace/article3.bundle "$ARTICLE3_BASE/repo"
  cd "$ARTICLE3_BASE/repo"
  git checkout -q --detach "$COMMIT"

  python -m article3.run --manual --gpu "$GPU" \
    --output "$ARTICLE3_BASE/evidence/$RUN" --cache "$ARTICLE3_BASE/cache" \
    --archives "$ARTICLE3_BASE/archives" --hourly-rate "$HOURLY_RATE" \
    --rental-start "$RENTAL_START" --work-stop "$WORK_STOP" --provider-stop "$STOP_BY" \
    --commit "$COMMIT" --image "$IMAGE"
)
```

The runner verifies the exact GPU SKU, disabled MIG, 80 GB memory class, compute capability 8.0/9.0, driver, BF16, vLLM 0.33.0 and PyTorch 2.14.0+cu130. It installs pinned Prometheus when needed and reuses a complete local model snapshot. It captures effective config and verifies FLASH_ATTN FA2 on A100 and FA3 on H100. Use the exact pinned image in the console. The manual runner records the supplied image reference and checks software versions inside the container.

The runner uses one server for all rates of each screening configuration, reusing the active server for the winner's extra probe when possible. Each formal configuration/seed group retains a fresh, equivalently warmed server. A persistent CPU benchmark worker reuses vLLM imports and gives each point a fresh upstream parser namespace, event loop, and seeded workload. Prometheus range series are fetched in one query per point. Goodput and cost aggregation, plots and SQLite export run locally. Nsight defaults to off. Append `--profile` to both launches only for an approved diagnostic run with time remaining after formal confirmation and fallback.

## Adaptive methodology

- **Comparison A** uses C0 (8192 batched tokens / 96 sequences). Start at 24 and 32 requests/s and use up to three coarse probes within 16–108 requests/s. Expand by 1.5× with only passes, lower by 1.5× with only failures, and bisect a valid pass/fail interval wider than 2 requests/s. Retain the 24 requests/s formal common anchor.
- **Comparison B** tests C1 (4096/96) and C2 (8192/128) at the same two GPU-local rates. Select the highest exploratory pass and nearest higher valid failure, highest two valid rates with only passes, or lowest two valid rates with only failures. With fewer than two valid C0 rates, the base alternatives use the common anchor pair. Matched points share rate, seed and request count. All exploratory runs use seed 0 and `max(512, ceil(20 × RPS))` requests.
- **C3 (8192/256)** uses C2's two boundary rates. Expand when at least 90% of the effective sequence cap and positive capacity waiting occur in at least 25% of the same aligned scrapes, with at least four such scrapes, KV use below 90%, and no preemptions. Also expand when a passing C2 converts a matched valid C0 negative into a pass or improves matched qualified token goodput by at least 5% at the upper rate. Match workload fingerprints for that comparison.
- **C4 (16384 / selected sequence limit)** inherits the sequence limit of the best passing 8192-token C0, C2 or C3 point. Test at that parent's two boundary rates when at least 5% of iterations in queued scrape intervals exceed the inclusive `le=7372` bucket, across at least three observed queued intervals, with KV headroom and TTFT pressure. Both endpoints must show capacity waiting for a queued interval. The TTFT trigger is p95 ≥400 ms or a TTFT violation in at least half of joint failures. The histogram counts computed prompt plus generation tokens. Counter resets, missing series and insufficient observations make the trigger unobservable.
- **Observability and extra probes.** Discard the first 20% of each send window and require at least 12 aligned healthy samples for expansion. Both GPUs have one additional C0 rate probe and one additional provisional-winner rate probe. Bisect a bracket wider than `max(2 requests/s, 10% of the lower endpoint)` or raise an all-pass edge by 25%, rounded up, with a shared ceiling of 135 requests/s. The same warm-server and budget checks apply to both GPUs. Record resolved or open brackets, invalid points, valid SLO failures, unobservable predicates, and candidates or probes skipped for budget. A resolved exploratory bracket records observed endpoints and width.
- **Formal confirmation.** Freeze selected cells, search decisions and one eligible lower fallback before using seeds 101, 202 and 303. Confirm the C0 common anchor, the C0 local chosen rate and the tuning winner, with duplicate cells removed. Each repetition uses `max(2048, ceil(60 × RPS))` requests. All three valid repetitions must achieve at least 95% joint attainment with TTFT ≤500 ms, TPOT ≤25 ms, and no sustained backlog growth. Preserve the prior dispatch, queue-validity, and fallback rules. A valid negative at the predefined target can trigger fallback within the time remaining.

The workload is the pinned Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, BF16 weights/KV, TP=1, no quantization, streaming chat, 512 nominal prompt tokens, 128 expected output tokens, temperature 0, ignore EOS and no client concurrency cap. Chunked prefill and asynchronous FCFS scheduling use 8,192 context and 0.92 GPU memory utilization with prefix cache disabled. The normalized exponential sender and planned-schedule fingerprints follow vLLM 0.33.0. Article #2 provenance is `b1f86c778cc0e4589683a59ea6f5946703abb9f6`.

Per-point output files and offline reports distinguish workload validity from valid SLO failures. If either selected formal point is missing, the economic comparison is unresolved. The report gives the observed qualified-goodput ratio for confirmed points when available and flags incomplete comparable search. Restrict conclusions to tested rates and the observed measurement horizon.

## Runtime and manual budget

Article #2 archived formal points sum to **19m 13s** of benchmark duration across 18 points. The archived stage spans **34m 07s** from the first recorded experiment artifact to the last formal validation. The 18 wrapper windows exceed benchmark durations by **19.12–20.24 seconds** each. Six launches took **43–79 seconds** to effective config capture, plus **19 seconds** of warmup wrapper time each. Setup, networking and live H100 timing remain unknown. The reported 22-minute prior execution is useful context for the benchmark workload.

| Planning case | A100 | H100 | Combined GPU compute |
| --- | ---: | ---: | ---: |
| Minimum feasible with fast setup and deduplicated cells | 26 min | 27 min | $2.92 |
| Realistic target with a cold start and one expansion | 40 min | 42 min | $4.53 |
| Conservative with both expansions, slower startup, and fallback allowance | 76 min | 74 min | $8.19 |
| Maximum nominal allocations | 86 min | 83 min | $9.21 |

These are per-second compute estimates at the reference rates, before separately billed storage. The 40/42-minute cases allow roughly 10 minutes for provisioning, model/setup and recovery, 12–14 minutes for launches and warmups, 5–7 minutes for screening workloads, and 10–12 minutes of formal request time. Fast cache/download access and a deduplicated formal grid shorten execution. A second expansion, a cold relaunch, extra-rate prompt generation, fallback and stalled transfers consume the upper allowance. The paid session captures `stage-timing.json`, per-launch timings, and client wall times to refine these estimates.

At $2.19/h the A100 runner stops new work at **80m 30s** after the recorded start. The console stop target is **85m 30s**, allowing five minutes for recovery and a final 30-second margin. At higher actual prices the time limit shortens. H100 also uses the remaining $10 campaign allowance after the earlier recorded spend. **The console target is a manual deadline. Neither `--manual` nor `--provider-stop` schedules a provider stop or stops billing.** Keep the console available and stop promptly after verified transfer or at the target if transfer remains incomplete.

## Evidence recovery and termination

From the workstation after the runner prints `archive ready`. A failed or cut-off run may still contain useful evidence.

```bash
ARTICLE3_REMOTE="/workspace/article3/$ARTICLE3_RUN/archives"
scp -P "$ARTICLE3_PORT" \
  "$ARTICLE3_SSH:$ARTICLE3_REMOTE/$ARTICLE3_RUN.tar.gz" \
  "$ARTICLE3_SSH:$ARTICLE3_REMOTE/$ARTICLE3_RUN.tar.gz.sha256" "$ARTICLE3_LOCAL/" &&
python -m article3.evidence verify "$ARTICLE3_LOCAL/$ARTICLE3_RUN.tar.gz"
```

After checksum verification, **Stop** the Pod in the console, then select **Terminate** and confirm it is gone. Record actual compute spend for the next session. If transfer is incomplete at the stop target, click **Stop**, leaving the persistent volume available for recovery. If available, use a zero-GPU recovery session after checking its separate CPU/storage charges. Termination deletes the dedicated volume disk.

If the runner exited before sealing and the archive paths are free, run the following on the recovery host with the persistent volume mounted.

```bash
source /workspace/session.env
ARTICLE3_BASE="/workspace/article3/$RUN"
cd "$ARTICLE3_BASE/repo"
python -m article3.evidence package "$ARTICLE3_BASE/evidence/$RUN" "$ARTICLE3_BASE/archives"
```

Preserve any incomplete archive under a different name before attempting repack, then repeat transfer and verification. Use `python -m article3.evidence extract` and `python -m article3.analysis campaign` locally. Optional Nsight exports can be processed with `article3.trace`. Kernel timeline activity characterizes recorded activity without directly measuring occupancy or bandwidth.

## References

- [vLLM 0.33.0 benchmark sender](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/benchmarks/serve.py)
- [vLLM 0.33.0 production metrics](https://docs.vllm.ai/en/v0.33.0/usage/metrics/)
- [RunPod lifecycle and data retention](https://docs.runpod.io/pods/manage-pods)
