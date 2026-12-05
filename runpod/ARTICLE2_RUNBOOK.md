# Article 2 — RunPod Reproduction Runbook

## 1. Pod configuration

- GPU: NVIDIA A100-SXM4-80GB
- Image: runpod/vllm-openai:1.0.1-vllmv0.33.0
- Container disk: 50 GB
- Start command: blank
- SSH: enabled
- Jupyter: disabled
- Public HTTP ports: none

Previously observed runtime:
- Python: 3.12.3
- vLLM: 0.33.0
- PyTorch: 2.14.0+cu130
- Host driver: 595.112.07
- Host CUDA support: 13.2

Verify runtime versions on every new Pod.

## 2. Fresh Pod bootstrap

Run on the Pod:

    unset RUNPOD_API_KEY

    apt-get update &&
    apt-get install -y git curl python-is-python3

    cd /workspace

    git clone -b article2-slo-optimization \
      https://github.com/cengizasmazoglu/llm-inference-perf-lab.git

    cd llm-inference-perf-lab

    git rev-parse HEAD
    git status --short

For formal experiments, checkout the approved pinned
commit before execution.

Do not reinstall Python, PyTorch or vLLM.

## 3. Runtime preflight

    bash runpod/preflight_article2.sh

    python --version
    vllm --version
    nvidia-smi

    vllm serve --help=all > /tmp/serve-help.txt 2>&1

    grep -E 'disable-prefix-caching|max-num-batched-tokens|max-num-seqs|max-num-active-seqs' \
      /tmp/serve-help.txt

    vllm bench serve --help=all > /tmp/bench-help.txt 2>&1

    grep -E 'goodput|tokenizer|save-detailed' \
      /tmp/bench-help.txt

## 4. Known compatibility issues

- Git was missing from the official image.
- Python 3 existed but the python alias was missing.
- Use python-is-python3 to align interpreter commands.
- Use --help=all for full vLLM CLI arguments.
- Use --disable-prefix-caching.
- Do not capture unrestricted RUNPOD environment variables.
- Unset RUNPOD_API_KEY before collecting environment data.
- Use an explicit metadata allowlist.
- Do not publish the original failed pilot artifacts.

Runtime fixes recovered from the first Pod are integrated
into the local worktree, pending commit.

## 5. Completed exploratory experiments

021: SLO pilot, 6 benchmark points.
022: Token budget screening, 9 benchmark points.
023: Sequence limit screening, 6 benchmark points.

Total: 21 benchmark points.

Leading configuration:
- max_num_batched_tokens=8192
- max_num_seqs=96

At 34 offered requests/sec:
- Default goodput: 21.12 requests/sec
- Candidate goodput: 31.65 requests/sec
- Default attainment: 66.41%
- Candidate attainment: 99.41%

These results are exploratory, not formal evidence.

## 6. Nsight preflight

Once Nsight is installed:

    nsys --version
    bash vllm/scripts/14_nsys_cuda_smoke.sh

Require successful CUDA kernel capture before profiling.

## 7. Artifact transfer

RunPod send/receive successfully transferred the
first session's 15 MB handoff.

On Pod:

    cd /workspace
    runpodctl send article2-handoff

On local laptop:

    cd ~/dev/article2-evidence
    runpodctl receive TRANSFER_CODE

Verify locally:

    cd article2-handoff
    sha256sum -c *.tar.gz.sha256

Terminate the Pod only after successful transfer,
checksum verification and preservation of code changes.

## 8. Pending additions

- Pinned formal experiment commit
- Prometheus installation and configuration
- Nsight installation
- GuideLLM isolated installation
- Formal experiment commands
- Automated evidence validation
- Clean-room reproduction


## 9. Automated Article 2 bootstrap

After cloning and checking out the approved commit,
execute on the RunPod container:

    unset RUNPOD_API_KEY
    bash runpod/bootstrap_article2.sh
    export PATH="$HOME/.local/bin:$PATH"

Do not execute the legacy setup_runpod.sh.
It installs the Article 1 inference stack.

Prometheus version: 3.13.6
Installation: runpod/install_prometheus_article2.sh
Archive integrity: pinned SHA-256 checksum.

No Python, PyTorch, CUDA or vLLM reinstallation
is required.

## 10. Prometheus observability

Configuration:
    runpod/prometheus-article2.yml

Validator:
    vllm/scripts/28_validate_prometheus.py

Formal experiment runner:
    vllm/scripts/25_run_slo_formal.sh

Scrape interval: 1 second.
Scrape timeout: 800 milliseconds.
Prometheus port: 19090 (loopback only).

Acceptance criteria:
- Successful scrape coverage >= 95%.
- Maximum scrape gap <= 3 seconds.
- Required engine metrics present.
- Measurement boundary coverage verified.

Offline integration test: PASSED.
Test source: actual Experiment 023 vLLM metrics.
Test duration: 20 seconds.
Successful scrapes: 19.
Coverage: 95%.
Maximum gap: 1 second.
Missing metrics: none.

Live GPU-runtime validation remains pending.


## 11. Nsight Systems profiling

On RunPod:

    bash runpod/install_nsys_article2.sh

    bash vllm/scripts/26_run_slo_nsys.sh

The runner includes the CUDA kernel capture smoke test.
Profiling evidence is separate from formal performance results.

## 12. GuideLLM independent validation

On RunPod:

    bash runpod/install_guidellm_article2.sh

    bash vllm/scripts/27_run_slo_guidellm.sh

GuideLLM version: 0.8.1.
Environment: ~/.venvs/guidellm-article2.
Installation is isolated from the vLLM runtime.

Compare default and 8192/96 configurations at
32, 34 and 36 offered requests/sec.

GuideLLM and vLLM use slightly different TPOT definitions.
Compare optimization trends, not exact metric equality.

Nsight and GuideLLM GPU-runtime validation remain pending.


## 13. Formal SLO validation

On RunPod:

    export PATH="$HOME/.local/bin:$PATH"
    bash vllm/scripts/25_run_slo_formal.sh

Experiment 024:
- Default versus 8192/96.
- Offered rates: 32, 34, 36 requests/sec.
- 2048 requests per measurement.
- Seeds: 101, 202, 303.
- 18 benchmark points.
- Continuous Prometheus collection.
- Effective scheduler configuration capture.
- Refined GPU telemetry alignment.

## 14. Prefill-heavy workload validation

On RunPod:

    bash vllm/scripts/31_run_slo_prefill.sh

Experiment 026:
- Nominal input length: 2048 tokens.
- Output length: 128 tokens.
- Offered rates: 8, 12, 16 requests/sec.
- Default versus 8192/96.
- 1024 requests per measurement.
- Seed: 505.
- Six exploratory benchmark points.

## 15. Offline validation results

- Independent SLO goodput verification: 21/21.
- Refined GPU telemetry alignment: 21/21.
- Maximum alignment difference: 83.42 milliseconds.
- Prometheus offline integration: passed.
- Preliminary recovered archive credential audit:
  zero potential matches.

GPU-runtime validation of the new experimental runners
remains pending.

## 16. Second Pod deployment: verified corrections

Experimental source commit:
b1f86c778cc0e4589683a59ea6f5946703abb9f6

### Workspace directory

Pods without persistent storage may not contain
/workspace.

Before cloning:

    mkdir -p /workspace
    cd /workspace

### Nsight Systems installation

The CUDA APT repository did not provide the
expected Nsight CLI packages.

The successful installation used the direct
NVIDIA Developer Tools Debian package.

Verified Nsight version:
2026.6.1.251-266139333969v0

Use runpod/install_nsys_article2.sh.

### Generated archives and Git cleanliness

Experiment archives can trigger the clean
worktree guard.

Generated archives must be ignored without
deleting experimental evidence or modifying
tracked experimental source files.

### CUDA capture finalization

The stop_profile endpoint may time out while
Nsight finalizes its report.

HTTP timeout alone does not establish failure.

Validate the resulting .nsys-rep file and
confirm that CUDA kernel data is present.

### Final experimental scope

021: SLO pilot — 6 measurements.
022: Token budget screening — 9 measurements.
023: Sequence limit screening — 6 measurements.
024: Formal SLO validation — 18 measurements.
025: Nsight profiling — 2 measurements.

Total: 41 measured benchmark points.

Experiments 026 and 027 are deferred.

### Final evidence validation

All five archives recovered and checksum verified.
Formal goodput independently verified: 18/18.
Prometheus scrape coverage: 100% in all 18 windows.
Scheduler configuration captures: 6/6.
Nsight CUDA reports and SQLite exports: 2/2.

No tracked runtime source modifications were made
during the second Pod session.

### Local analysis utilities

24_analyze_slo.py
32_analyze_prometheus.py
33_analyze_nsys.py
34_plot_article2.py

Five publication figures generated in PNG and SVG.

### Scientific limitations

The tuned configuration improved primary SLO
goodput in all nine matched formal comparisons.

However, neither configuration consistently
satisfied the 95% joint SLO requirement at
any formally tested arrival rate.

Nsight results are diagnostic measurements,
not uninstrumented performance measurements.

Kernel activity is not SM occupancy or
memory bandwidth utilization.
