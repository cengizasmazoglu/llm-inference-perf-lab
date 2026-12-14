# Article #3 fresh-Pod runbook

This is the prospective runbook. All commands in the deployment and recovery sections are for a later, separately authorized rental. Article #3 compares A100 SXM 80 GB and H100 SXM 80 GB using the architecture-native FlashAttention implementation under the same serving flags. Article #2 experimental provenance is `b1f86c778cc0e4589683a59ea6f5946703abb9f6`. The new branch starts at `b7dcc9b` for the later deployment and analysis fixes.

## 1. Offline preparation

Use the clean `article3-gpu-economics` worktree. Python 3.12 and the existing NumPy and Matplotlib dependencies are sufficient for local validation. The controller uses the Python standard library, Git, SSH and SCP. It does not call any provisioning endpoint.

```bash
export ARTICLE3_CAMPAIGN="$HOME/dev/article3-evidence/campaign-01"
python -m unittest discover -s article3/tests -v
python -m article3.control prepare --campaign "$ARTICLE3_CAMPAIGN"
python -m article3.control plan --gpu a100
python -m article3.control plan --gpu h100
python -m article3.control resolve-image
```

`prepare` stores a Git bundle outside the checkout. It includes only committed objects reachable from the Article #3 branch. The controller verifies that bundle’s commit before starting work and checks the transfer digest on the Pod.

Use the pinned Linux amd64 image `runpod/vllm-openai@sha256:19abdf19f716c36037fcff14d053951d8c93f3510fb5e5385e5954cb7a0bbc6f` on both Pods. It was resolved from the Article #2 tag `runpod/vllm-openai:1.0.1-vllmv0.33.0`. If a new registry lookup differs, keep the committed digest and investigate the tag change. The Article #2 evidence did not retain its original digest. The controller checks the provider-reported image reference, and the runners verify the runtime versions and record package versions, the benchmark source hash, pinned snapshot hashes, and effective configuration.

Optional read-only local evidence checks produce no files in the historical directories.

```bash
python -m article3.analysis historical \
  "$HOME"/dev/article2-evidence/article2-handoff/*.tar.gz \
  "$HOME"/dev/article2-evidence/article2-final-handoff/024*.tar.gz
promtool check config runpod/prometheus-article3.yml
```

## 2. Provision one dedicated Pod at a time

In the RunPod console choose Secure Cloud, on-demand, one full GPU, the image pinned above, blank start command, a 50 GB container disk, and a persistent volume disk mounted at `/workspace` (20 GB is a starting size). Enable direct SSH and expose only `22/tcp`. Use your registered SSH public key and disable Jupyter. Leave the user environment empty. Do not inject the RunPod key, an HF token or unrelated credentials into the Pod.

| Plan | RunPod GPU listing | Example Pod name | Reference rate | Budgeted maximum at reference rate |
| --- | --- | --- | ---: | ---: |
| `a100` | `NVIDIA A100-SXM4-80GB` | `article3-a100-campaign-01` | $2.19/h | 86 min |
| `h100` | `NVIDIA H100 80GB HBM3` | `article3-h100-campaign-01` | $4.39/h | 83 min |

Before deploying, have the bundle, controller command, and provider API access ready. Record the console’s rate and start the controller immediately after the dedicated Pod ID is available. The controller includes time since provider creation in its estimate and applies a provider-side `stopAt` timer before SSH, checkout, or model download. Retain access to the console during deployment. If the timer cannot be verified, the controller attempts to stop the scoped Pod. Use the console to confirm that compute has stopped if teardown cannot be verified.

Use the same protected campaign directory for both GPUs. RunPod credentials stay on the workstation. Enter a scoped key with `pods:read` and `pods:write` without echoing it.

```bash
read -rs -p 'RunPod API key: ' RUNPOD_API_KEY
printf '\n'
export RUNPOD_API_KEY
ARTICLE3_IMAGE='runpod/vllm-openai@sha256:19abdf19f716c36037fcff14d053951d8c93f3510fb5e5385e5954cb7a0bbc6f'
read -r -p 'A100 Pod ID: ' ARTICLE3_A100_POD
python -m article3.control run --gpu a100 --pod "$ARTICLE3_A100_POD" \
  --name article3-a100-campaign-01 --campaign "$ARTICLE3_CAMPAIGN" \
  --image "$ARTICLE3_IMAGE" --profile
```

Run the H100 plan after the first receipt shows termination and the archive checksum has been verified.

```bash
read -r -p 'H100 Pod ID: ' ARTICLE3_H100_POD
python -m article3.control run --gpu h100 --pod "$ARTICLE3_H100_POD" \
  --name article3-h100-campaign-01 --campaign "$ARTICLE3_CAMPAIGN" \
  --image "$ARTICLE3_IMAGE" --profile
unset RUNPOD_API_KEY
```

Match the Pod names to the console values exactly. Omit `--profile` on both commands for a performance-only campaign. To allow the optional extra scheduler probe, add `--extra-probe` to both invocations. Supply `--identity /path/to/private-key` only if the registered key is unavailable through the default OpenSSH identities or local agent. SSH host keys use trust on first use and are checked on later connections.

The controller limits each architecture to its reference dollar allocation ($3.139 A100, $6.073 H100), its planned runtime ceiling and the remaining $10 campaign allowance. Higher actual prices shorten the slot. The provider cutoff is set 30 seconds before that computed ceiling, and the runner stops new work five minutes before the verified provider cutoff. The controller retrieves and checks the sealed archive, then requests deletion and verifies that lifecycle state. If it cannot recover the archive, it requests **stop** rather than deleting the persistent volume. The provider timer continues to protect GPU billing if the controller or SSH session is interrupted. Schedule latency and provider accounting can differ from local estimates, so reconcile final billing in the console.

## 3. Frozen workload and decisions

- Same Qwen2.5-3B-Instruct snapshot at `aa8e72537993ba99e69dfaafa59ed015b17504d1`, vLLM 0.33.0, PyTorch 2.14.0+cu130, BF16 weights and KV cache, TP=1, no quantization. Validate exact SKU, 80 GB class memory, compute capability 8.0/9.0, MIG disabled, compatible driver, and a CUDA BF16 operation. The streaming warmup checks inference. FLASH_ATTN is explicit and the startup log must confirm FA2 on A100 or FA3 on H100. Capture effective cache and GPU block counts, scheduler limits and graph settings.
- The benchmark sends streaming chat at 512 nominal input tokens, 128 expected output tokens, temperature 0, ignore EOS, and no client concurrency cap. The engine uses maximum length 8192, memory utilization 0.92, FCFS, chunked prefill and asynchronous scheduling, with prefix caching off. Actual input and output length distributions come from detailed benchmark results.
- At burstiness 1.0, the client draws exponential interarrival gaps, sums them and scales the cumulative schedule so the final planned submission occurs at `N/R` seconds. The benchmark uses the upstream 0.33.0 sender and streaming client. Client progress bars are suppressed, and the worker multiprocessing method is fixed to spawn on both GPUs. The observer saves the pre-send RNG state and the ordered requests, then independently reconstructs and fingerprints the exact planned delays after the measured run. It also hashes the ordered prompts or prebuilt messages and length parameters. Analysis requires matching hashes for matching rate, request count and seed across configurations and Pods.
- C0 **8192/96** starts at **24 and 32 requests/s**. Screening uses seed `0` and 512 requests. A valid, stable point at 95% joint attainment is an exploratory pass. Add up to three common-config probes. Bisect between the highest pass and the nearest observed failure above it until the gap is at most 2 requests/s. With passes only, multiply the largest attempted rate by 1.5 and round down. With failures only, divide the lowest attempted rate by 1.5 and round to the nearest integer. Search limits are 16–108 requests/s. The planner records open or nonmonotone exploratory brackets. It skips further common probes with less than 28 minutes before the work cutoff, and skips the alternative search with less than 34 minutes. Comparison B stays unresolved if either GPU did not complete two valid trials of each alternative.
- Test C1 **4096/96** and C2 **8192/128** at the same two GPU-local rates, using the pass/fail pair when available. With only passes, use the rates nearest the best observed passing boundary. If no point passed, use the two lowest attempted rates. In the optional extension, give the leader one extra adjacent probe if time permits. Select among passing, valid non-growing points. Prefer 98% attainment, then higher qualified output token goodput, joint attainment, offered rate and lower candidate index, in that order. C0 remains eligible.
- Write the formal plan before using seeds **101, 202, and 303**. Run C0 at 24 requests/s on both, C0 at the selected local eligible rate, and the selected tuning winner at its eligible rate. Deduplicate identical cells. Without a suitable screening point, omit that cell and retain the common 24 requests/s point. Rotate rate and configuration ordering. Each fresh launch gets 64 warmup requests at 10 requests/s and must return to an observable idle state before measurement. Formal count is `max(2048, ceil(60 × R))` per repetition. Reuse matched held-out seeds across platforms and settings.
- Freeze one possible lower-rate fallback per GPU from an already-screened passing rate for the same configuration, excluding already planned cells. Use the same ranking and prioritize the tuning selection, then C0’s local selection, then the 24 requests/s anchor. Only a valid negative at the frozen target and sufficient time can trigger those three fallback repetitions. Retain rejected, incomplete, and failed measurements.

### Measurement validity and service compliance

Dispatch validity requires complete timestamps and recorded results, realized send duration within ±2% of the planned send horizon, p99 request-start lag at most 20 ms, maximum lag at most 100 ms, no timestamp more than 20 ms ahead of the reconstructed schedule, and p99 client-side queue delay at most 10 ms. Timings are taken immediately before the HTTP client submits and are not packet timestamps. One-second Prometheus samples must cover at least 95% of the measurement with gaps at most three seconds and all required metrics present. The queue rule discards the first 20% of the arrival window and divides the rest into three equal bins. With sufficient samples, flag sustained growth when both successive median waiting-request increases are at least one and the last median exceeds the first by at least three. Formal windows require at least three samples in each bin. Short screens and traces require at least one sample per bin. The rule is a finite-window backlog check.

Correctly dispatched overload is a valid negative. A request qualifies only when it succeeds, has at least two actual output tokens, and satisfies both TTFT ≤500 ms and TPOT ≤25 ms, where TPOT is `(E2E − TTFT)/(actual output tokens − 1)`. Failed or unrecorded requests earn zero qualifying tokens and remain in the planned request denominator. An incomplete record makes the measurement invalid. Hold **all three** valid repetitions of a cell to at least 95% joint attainment and no sustained backlog growth before confirming it.

Report the highest confirmed tested rate within each arm and the observed run horizon. Compare the steady-operation price per million qualified output tokens from actual token goodput. The pooled cell estimator uses total qualifying tokens divided by total benchmark duration through final completion. At reference prices H100 must exceed **2.0046×** A100’s qualified token goodput to be cheaper. Use actual rates for the observed break-even calculation. Report unresolved comparisons if either GPU lacks a confirmed cell in that arm. Per-run costs for SLO failures are descriptive only. Keep campaign expenditure and diagnostic trace results outside the operating cost comparison.

### Expected paid time

| Stage | A100 min | H100 min |
| --- | ---: | ---: |
| Image, workspace and runtime preflight | 10 | 10 |
| Model and tokenizer download and verification | 8 | 8 |
| Common screening with restart and warmup | 7 | 7 |
| Scheduler screening with restarts and warmups | 9 | 9 |
| Formal repetitions with launches, warmups and request drain | 26 | 23 |
| Optional matched Nsight capture, smoke and summary | 7 | 7 |
| Packaging, transfer, verification and teardown | 5 | 5 |
| Planned total | 72 | 69 |
| Additional contingency for fallback and delays | 14 | 14 |

At the reference rates the planned stage envelope is **$7.68**. The maximum allocation with contingencies is **$9.21**, before storage. The 30-second provider margin trims the paid runtime targets slightly. The same Pod and cached snapshot are reused throughout each architecture session. Reduce optional work first if setup or formal work runs long. Nsight is last, on C0 at 24 requests/s with 384 requests, and is eligible only with at least seven minutes remaining.

## 4. Recovery and verification

An interrupted controller records the lifecycle and estimated compute spend in `a100/receipt.json` or `h100/receipt.json` under the campaign directory. A partial or failed experimental run can still contain useful evidence. If automatic transfer failed and the Pod is still reachable, use its direct SSH endpoint and exact dedicated Pod name to get the sealed archive. If the timer already stopped it, verify compute has stopped and use a **zero-GPU** recovery session on the same persistent volume if available. Review any separate CPU/storage charges. Keep the Pod stopped when recovery is unavailable and preserve the volume.

```bash
read -r -p 'Direct SSH host (user@host): ' ARTICLE3_SSH
read -r -p 'Direct SSH port: ' ARTICLE3_SSH_PORT
read -r -p 'Exact Article #3 Pod name: ' ARTICLE3_RUN
mkdir -p "$ARTICLE3_CAMPAIGN/recovered"
scp -P "$ARTICLE3_SSH_PORT" \
  "$ARTICLE3_SSH:/workspace/article3/$ARTICLE3_RUN/archives/$ARTICLE3_RUN.tar.gz" \
  "$ARTICLE3_SSH:/workspace/article3/$ARTICLE3_RUN/archives/$ARTICLE3_RUN.tar.gz.sha256" \
  "$ARTICLE3_CAMPAIGN/recovered/"
python -m article3.evidence verify "$ARTICLE3_CAMPAIGN/recovered/$ARTICLE3_RUN.tar.gz"
```

If the runner exited before sealing, verify it is stopped and build the archive from the dedicated worktree on the recovery host. If a partial archive exists without a checksum, preserve it separately first so the repack cannot overwrite it.

```bash
cd "/workspace/article3/$ARTICLE3_RUN/repo"
python -m article3.evidence package \
  "/workspace/article3/$ARTICLE3_RUN/evidence/$ARTICLE3_RUN" \
  "/workspace/article3/$ARTICLE3_RUN/archives"
```

After verifying the recovered archive locally, terminate the dedicated Pod in the console and confirm it is gone. Use the original receipt and console billing for reconciliation. The controller blocks a new GPU session while the previous receipt is unresolved. After console termination, reconcile the local receipt using the verified archive. Set the GPU slot to the appropriate architecture.

```bash
ARTICLE3_GPU=a100
python -m article3.control reconcile \
  --receipt "$ARTICLE3_CAMPAIGN/$ARTICLE3_GPU/receipt.json" \
  --archive "$ARTICLE3_CAMPAIGN/recovered/$ARTICLE3_RUN.tar.gz"
```

## 5. Offline analysis

```bash
mkdir -p "$ARTICLE3_CAMPAIGN/extracted"
python -m article3.evidence extract \
  "$ARTICLE3_CAMPAIGN/a100/article3-a100-campaign-01.tar.gz" "$ARTICLE3_CAMPAIGN/extracted"
python -m article3.evidence extract \
  "$ARTICLE3_CAMPAIGN/h100/article3-h100-campaign-01.tar.gz" "$ARTICLE3_CAMPAIGN/extracted"
python -m article3.analysis campaign "$ARTICLE3_CAMPAIGN/extracted/"article3-* \
  --receipt "$ARTICLE3_CAMPAIGN/a100/receipt.json" \
  --receipt "$ARTICLE3_CAMPAIGN/h100/receipt.json" \
  --output "$ARTICLE3_CAMPAIGN/analysis"
```

The report contains per-repetition and pooled results, launch and measurement evidence, joint attainment plots, and the economic comparison for the common load, Comparison A and the selected Comparison B configuration. Use the SHA-256 evidence, raw Prometheus windows, GPU monitor CSVs, CPU allocation records and effective configuration files to investigate discrepancies. Inspect host/driver, CPU and clock differences before attributing a performance difference to the GPU architecture.

Export Nsight diagnostics locally with a compatible Nsight Systems version.

```bash
nsys export --type sqlite --output /tmp/article3-h100.sqlite \
  "$ARTICLE3_CAMPAIGN/extracted/article3-h100-campaign-01/launches/profile-C0/profile.nsys-rep"
python -m article3.trace /tmp/article3-h100.sqlite --flash-version 3 \
  --output "$ARTICLE3_CAMPAIGN/analysis/h100-trace.json"
```

Use `--flash-version 2` and the corresponding input and output paths for A100. Kernel classifications are descriptive and architecture-dependent. Kernel timeline activity cannot establish SM occupancy, memory bandwidth or tensor-core utilization.

## References

- [Article #2 reproducibility and workload](https://produckai.com/blog/vllm-slo-tuning-a100/)
- [vLLM 0.33.0 arrival sampling and completion timing](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/benchmarks/serve.py)
- [vLLM 0.33.0 attention backend support](https://docs.vllm.ai/en/v0.33.0/design/attention_backends/)
- [RunPod timer, recovery state transition and termination](https://docs.runpod.io/api-reference-v2/pods/update-a-pod), [state transition](https://docs.runpod.io/api-reference-v2/pods/trigger-a-pod-state-transition), [termination](https://docs.runpod.io/api-reference-v2/pods/terminate-a-pod)
