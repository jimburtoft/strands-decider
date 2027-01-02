# Inference server

Strands Decider ships with a small HTTP server so your applications can keep
one model loaded and ask it many questions over the network. The server runs
the same engine as the CLI, so the answers match `strands-decider ask`.

## Install and serve

```bash
pip install strands-decider
strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v1-2610 --port 8000
```

On first start the engine downloads the checkpoint and warms every request
shape so later requests do not pay a one-time compile cost.

## HTTP API

The server exposes three endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/systemone` | Ask one or more questions about a shared state. |
| `GET` | `/health` | Liveness, plus device and vision flags. |
| `GET` | `/ping` | Readiness without touching the engine. |

With `--device neuron`, `/health` and `/ping` answer `503` with
`{"status": "closed"}` once the backend has shut down, for example because one
of its worker processes failed alone. The server's log says why. Restart the
server to serve again.

A request picks a question type for each question. The server encodes the
shared state once and evaluates every question against that encoding:

```bash
curl -s localhost:8000/v1/systemone -H 'content-type: application/json' -d '{
  "state": "Refund request from customer in EU for a damaged item.",
  "questions": {
    "queue":  {"type": "choice", "instructions": "Which queue handles this?",
               "criteria": {"refunds": "refund request", "returns": "return request",
                            "complaints": "complaint", "general": "other"}},
    "urgent": {"type": "noul",   "instructions": "Is this time-sensitive?"},
    "sev":    {"type": "score",  "instructions": "How severe is the complaint?",
               "criteria": ["minor", "moderate", "major"]}
  }
}'
```

The response names the selected option for each `choice`, the probability for
each `noul`, and the expected level with its distribution for each `score`.
Every answer includes a calibrated confidence.

## Devices

The server picks a device automatically — `cuda`, then `mps`, then `cpu`. Pass
`--device` to override. On Apple silicon, `--device mlx` runs the torso on
Metal through mlx-lm. `--device neuron` runs on AWS Trainium2 and is never
picked automatically.

| Flag | Install | Target |
| --- | --- | --- |
| `--device cuda` | `pip install "strands-decider[cuda]"` | NVIDIA GPU on Linux or WSL2. |
| `--device mps` | `pip install strands-decider` | Apple silicon GPU. |
| `--device mlx` | `pip install "strands-decider[mlx]"` | Apple silicon GPU through mlx-lm. |
| `--device cpu` | `pip install strands-decider` | CPU-only hosts. |
| `--device neuron` | Inside the Neuron container, see [below](#aws-trainium2---device-neuron) | AWS Trainium2 through TorchNeuron. |

### AWS Trainium2 (`--device neuron`)

The Neuron backend splits a v2 model checkpoint's text decoder over several
NeuronCores by tensor parallelism, one worker process per core. The 26B-A4B
and the 31B also take images: the vision tower's encoder layers split over the
same cores and its soft tokens replace the state's image placeholders. When the
tower's heads or MLP columns don't divide the cores (the 26B-A4B's 16 heads and
4,304 columns at 32 or 64 cores), they split over the greatest common divisor's
groups of cores instead. Other checkpoints and `STRANDS_NEURON_VISION=0` start
without it, with a warning: images then get 422. It runs bfloat16, always encodes the state
once per pass, and serves prompts up to the checkpoint's validated length
(32,768 tokens for the v2 models). A mixture-of-experts checkpoint (26B-A4B)
also splits its experts over the cores, and uses all 64 NeuronCores of a
`trn2.48xlarge` by default: each core runs its experts on every token, so more
cores do less each. The checkpoints it has been checked on are listed with
their measurements under [Checked checkpoints](#checked-checkpoints).

**Requirements.** A Trainium2 instance (tested on `trn2.48xlarge`), and the
Neuron deep learning container with PyTorch 2.14 and TorchNeuron from Neuron
SDK 2.34.0
(`public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04`),
which carries the Neuron Runtime 2.36 that its compiled graphs need.

**Getting a Trainium2 instance.** The AWS Neuron documentation covers each way
to get one ([Deploy on AWS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/deploy/index.html)):

- **Amazon EC2:** launch a trn2 instance, for example from a
  [Neuron Deep Learning AMI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/deploy/environments/dlami.html),
  which has the Neuron driver, and run the Neuron PyTorch container on it
  ([PyTorch DLC setup](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/setup/pytorch/dlc.html)).
- **Amazon EKS:** add trn2 nodes and install the Neuron device plugin
  ([Kubernetes getting started](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/deploy/eks/setup.html)).
- **Amazon SageMaker:** see
  [Neuron on SageMaker](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/deploy/sagemaker/index.html),
  and check that the SageMaker feature you use offers trn2 instances.

Use the container's `torch` and `torch-neuronx`: a `pip install` that replaces
them breaks the backend. Install into a virtual environment that sees the
container's packages, with the Neuron stack pinned:

```bash
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip list | awk '$1 ~ /^(torch|torch-neuronx|neuronx-cc|nki|numpy)$/ {print $1"=="$2}' > neuron.txt
pip install -c neuron.txt "strands-decider[neuron]"
strands-decider serve "$CHECKPOINT" --device neuron --port 8000   # a checked checkpoint
```

`torchvision` is a dependency only for the 12B's image processor. If pip can't
find a `torchvision` that matches the container's `torch`, install
strands-decider with `--no-deps` and its other dependencies under the same
constraints file. The Neuron backend doesn't need `torchvision`. The SDK 2.34
container ships none; to add the CPU build that matches its `torch` without
touching `torch`, use `pip install --no-deps --index-url
https://download.pytorch.org/whl/cpu torchvision==0.29.0+cpu`.

**Start-up.** Each worker loads only its slice of the weights, then compiles
the graphs for the common request shapes, or loads them from the compile cache.
With the cache warm, start-up is the weight load and a cache read per shape. A request whose
shape bucket hasn't been compiled yet pays that compile once, from about 40
seconds for a short prompt to several minutes at 32K tokens. Keep the cache on
persistent storage with TorchNeuron's `TORCH_NEURONX_NEFF_CACHE_DIR` and
`TORCH_NEURONX_HLO_CACHE_DIR`. Put `TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR` on a
local disk.

#### Checked checkpoints

Each was measured on a `trn2.48xlarge` at LNC=2, in bfloat16, with Neuron SDK
2.33.1, against its own references with `tools/parity.py`. Conformance means at
least 1,000 questions, top-1 agreement of at least 0.98 and a mean absolute
probability difference of at most 0.02 (`tests/core_conformance.py`). Each
checkpoint's conformance was checked again on Neuron SDK 2.34.0, at the layout
given for it under "Several copies per instance" below, and holds within the
same bounds.

| Checkpoint | NeuronCores | Typed Decisions request, p50 | One question at 4K / 32K tokens | Conformance |
| --- | --- | --- | --- | --- |
| `StrandsAgents/strands-decider-E2B-gemma4-v2-2611` | 8 | 13.1 ms (about 1K tokens, five questions) | 29 ms / 407 ms | Golden vectors up to 32K tokens: 1,227 questions, top-1 0.998, mean \|dp\| 0.003. Typed Decisions against a float32 CPU run (no published predictions): 2,000 decisions, top-1 0.995, mean \|dp\| 0.004, accuracy 0.693 (CPU 0.693). JevBench: 203 of 231 (87.9; published 87.4). |
| `StrandsAgents/strands-decider-E4B-gemma4-v2-2611` | 8 | 22.1 ms (about 1K tokens, five questions) | 67 ms / 920 ms | Golden vectors up to 32K tokens: 1,227 questions, top-1 0.998, mean \|dp\| 0.002. Typed Decisions against a float32 CPU run (no published predictions): 2,000 decisions, top-1 0.997, mean \|dp\| 0.003, accuracy 0.742 (CPU 0.743). JevBench: 204 of 231 (88.3; published 88.3). |
| `StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611` | 64 | 33.4 ms (about 1K tokens, five questions) | 114 ms / 1.17 s | Golden vectors up to 32K tokens: 1,227 questions, top-1 0.991, mean \|dp\| 0.009. Typed Decisions against a float32 CPU run of the transformers backend (the checkpoint publishes no predictions): 2,000 decisions, top-1 0.986, mean \|dp\| 0.012, accuracy 0.754 (CPU run 0.757). JevBench: 214 of 231 (92.6; published 92.6). |
| `StrandsAgents/strands-decider-12B-gemma4-v2-2611` | 16 | 40.6 ms (about 1K tokens, five questions) | 135 ms / 1.6 s | Golden vectors up to 32K tokens: 1,227 questions, top-1 0.992, mean \|dp\| 0.004. Typed Decisions against a float32 CPU run of the transformers backend (the checkpoint publishes no predictions): 2,000 decisions, top-1 0.991, mean \|dp\| 0.007, accuracy 0.740 (CPU run 0.739). JevBench: 212 of 231 (91.8; published 92.2). |
| `StrandsAgents/strands-decider-31B-gemma4-v2-2611` | 16 | 69.7 ms (about 1K tokens, five questions) | 289 ms / 3.3 s | Golden vectors up to 32K tokens: 1,227 questions, top-1 0.998, mean \|dp\| 0.003. Typed Decisions against the published predictions: 2,000 decisions, top-1 0.994, mean \|dp\| 0.005, accuracy 0.763 (published 0.761). JevBench: 215 of 231 (93.1; published 93.1). |

**Several copies per instance.** For throughput rather than single-request
latency, run several servers on one instance, each on its own NeuronCores
(`STRANDS_NEURON_TP` and `STRANDS_NEURON_CORES`) and port. Pin each one to the
vCPUs of its cores' NUMA node, and set `STRANDS_NEURON_THREADS=1`.
`tools/neuron/serve_copies.sh` starts them this way (`tools/neuron/cpusets.py`
picks the vCPUs), each with its own collectives root port on 127.0.0.1, and
`tools/neuron/throughput.py` measures them together with one closed-loop client
per copy. More, smaller copies usually do more work per instance, even though
each request takes longer. Let one server compile a layout's shapes before
starting the others: copies compiling at once share the host's CPUs.

For throughput, run the E2B and the E4B as 16 copies of 4 NeuronCores, which
serve more requests per instance than 8 copies of 8. Measured on a `trn2.48xlarge` with the 231 JevBench requests, one
in flight per copy, with Neuron SDK 2.34.0:

| Checkpoint | Copies x NeuronCores | One question: requests per second, p50 / p95 | 30 questions about one state: requests per second, p50 / p95 |
| --- | --- | --- | --- |
| E2B | 16 x 4 | 939, 13 / 36 ms | 225, 46 / 208 ms |
| E4B | 16 x 4 | 577, 18 / 69 ms | 109, 96 / 421 ms |

The 26B-A4B was measured on a `trn2.48xlarge` with the 231 JevBench requests,
one in flight per copy (the last two rows with Neuron SDK 2.34.0, the others
with 2.33.1):

| Copies x NeuronCores | Routed experts | One question: requests per second, p50 / p95 | 30 questions about one state: requests per second, p50 / p95 |
| --- | --- | --- | --- |
| 1 x 64 | off | about 26, 38 / 96 ms | about 8.8, 114 / 416 ms |
| 8 x 8 | off | 104, 34 / 260 ms | 17.1, 355 / 1,160 ms |
| 16 x 4 | off | 114, 49 / 478 ms | 18.7, 661 / 1,877 ms |
| 8 x 8 | `STRANDS_NEURON_MOE_ROUTED=2048` | 133, 34 / 160 ms | 28.4, 202 / 780 ms |
| 16 x 4 | `STRANDS_NEURON_MOE_ROUTED=2048` | 169, 50 / 243 ms | 36.5, 316 / 979 ms |
| 8 x 8 | `STRANDS_NEURON_MOE_ROUTED=2048`, `STRANDS_NEURON_BUCKETS=fine` | 138, 31 / 159 ms | 27.9, 203 / 749 ms |
| 16 x 4 | `STRANDS_NEURON_MOE_ROUTED=2048`, `STRANDS_NEURON_BUCKETS=fine` | 172, 48 / 247 ms | 37.8, 321 / 945 ms |

Without routed experts, each NeuronCore runs its share of the experts on every token, and with
30 questions per request (2,700-6,400 tokens) that compute bounds the instance at 17-19
requests per second. With `STRANDS_NEURON_MOE_ROUTED`, each expert runs on its routed tokens
only. Compiling its graphs for the 30-question buckets takes about 40 minutes the first time;
later servers reuse them from the compile cache (keep `NKI_ENABLE_TRACE_CACHE` at its default,
`1`). For many-question traffic, 8 x 8 with routed experts and fine buckets keeps the median
30-question request near 200 ms; 16 x 4 serves the most requests per instance, at about 320 ms.
`STRANDS_NEURON_BUCKETS=fine` adds about 11 compiled graphs for this traffic.

The 12B and the 31B serve more requests per instance as smaller copies than
their checked layout. Measured on a `trn2.48xlarge` with the 231 JevBench
requests, one in flight per copy, with Neuron SDK 2.34.0:

| Checkpoint | Copies x NeuronCores | Options | One question: requests per second, p50 / p95 | 30 questions about one state: requests per second, p50 / p95 |
| --- | --- | --- | --- | --- |
| 12B | 32 x 2 | `STRANDS_NEURON_BUCKETS=fine`, `STRANDS_NEURON_MLP_KERNEL=1` | 248, 58 / 443 ms | 37, 634 / 2097 ms |
| 31B | 16 x 4 | `STRANDS_NEURON_MLP_KERNEL=1` | 89, 100 / 584 ms | 13, 846 / 2731 ms |

The 31B runs out of device memory at 4 NeuronCores per copy with
`STRANDS_NEURON_BUCKETS=fine`, so it keeps the default buckets.

With the routed-experts kernel's static first chunk, three layers per graph,
the host BLAS cap and LNC=1, on Neuron SDK 2.34.0 (DLAMI torch-neuronx venv,
Python 3.12), one closed-loop client per copy. Each row names the change in this
branch's history that carries the code it was measured with (by commit subject, since
hashes change when the branch is rebased): "one BLAS thread" is "perf(neuron): one BLAS
thread for the host's readout"; "LNC=1 docs" is "docs(neuron): how to run at LNC=1, and
the 26B-A4B's throughput per commit" (with the routed-experts crossover at 768 / 512).
The rows were measured before this branch was rebased, at commits with the same changes.
Each was run with `STRANDS_NEURON_BUCKETS=fine
STRANDS_NEURON_THREADS=1 CKPT=<checkpoint> REQUESTS=<JevBench requests>
OUT=<dir> tools/neuron/tput_run.sh` and the variables shown:

| Copies x NeuronCores | Change | Variables | One question: requests per second, p50 / p95 | 30 questions: requests per second, p50 / p95 |
| --- | --- | --- | --- | --- |
| 16 x 4 | one BLAS thread | `CORES=4 COPIES=16 STRANDS_NEURON_MOE_ROUTED=2048` | 173, 47 / 246 ms | 37.7, 319 / 941 ms |
| 16 x 4 | LNC=1 docs | `CORES=4 COPIES=16 STRANDS_NEURON_MOE_ROUTED=768` | 177, 49 / 241 ms | 40.6, 301 / 944 ms |
| 8 x 8 | LNC=1 docs | `CORES=8 COPIES=8 STRANDS_NEURON_MOE_ROUTED=768` | 136, 32 / 162 ms | 28.3, 206 / 757 ms |
| 16 x 8, LNC=1 | one BLAS thread | `NEURON_LOGICAL_NC_CONFIG=1 CORES=8 COPIES=16 STRANDS_NEURON_MOE_ROUTED=2048` | 173, 46 / 222 ms | 37.9, 283 / 793 ms |
| 16 x 8, LNC=1 | LNC=1 docs | `NEURON_LOGICAL_NC_CONFIG=1 CORES=8 COPIES=16 STRANDS_NEURON_MOE_ROUTED=512` | 198, 47 / 217 ms | 46.2, 285 / 787 ms |

Without the BLAS cap (`STRANDS_NEURON_HOST_BLAS_THREADS=0`), 16 x 4 at the BLAS-cap commit
serves 146 one-question requests per second: numpy's BLAS pool spins a thread
per vCPU in every copy.

**LNC=1.** A trn2 NeuronCore is two physical cores run as one logical core
(LNC=2, the default). With `NEURON_LOGICAL_NC_CONFIG=1` in the server's
environment, each physical core is its own logical NeuronCore: a trn2 device
has 8 instead of 4 and a `trn2.48xlarge` 128 instead of 64, and
`STRANDS_NEURON_TP` and `STRANDS_NEURON_CORES` count those cores (copy `i` of
8-core copies takes cores `8i` to `8i+7`, one device each). The routed-experts
kernel and the NKI Library kernels then run on one physical core each, and each
core has half a device's HBM bank (about 12 GB), so the 26B-A4B needs at least
8 cores per copy at LNC=1. Run every process on a device at the same LNC. For the 26B-A4B, `STRANDS_NEURON_MOE_ROUTED=512` is fastest at LNC=1
(`768` at LNC=2). Several copies:

```bash
export NEURON_LOGICAL_NC_CONFIG=1 STRANDS_NEURON_MOE_ROUTED=512 STRANDS_NEURON_BUCKETS=fine STRANDS_NEURON_THREADS=1
CKPT=StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611 CORES=8 COPIES=16 OUT=out tools/neuron/serve_copies.sh
```

**Environment variables.**

| Variable | Default | Effect |
| --- | --- | --- |
| `STRANDS_NEURON_TP` | `64` for a mixture of experts; else `8` for checkpoints up to 18 GB, else `16` | NeuronCores (and worker processes) the model is split over. |
| `STRANDS_NEURON_CORES` | first `TP` cores | Which NeuronCores to use, such as `16-31`; sets `NEURON_RT_VISIBLE_CORES`. Lets several servers share an instance. |
| `STRANDS_NEURON_WARM` | `default` | Shapes compiled at start-up: `default`, `none`, or `state:question tokens:questions,...`, such as `512:640:5`. |
| `STRANDS_NEURON_EAGER` | `0` | `1` runs op by op without `torch.compile` (slow; for debugging). |
| `STRANDS_NEURON_CC_FLAGS` | the 26B-A4B, E2B and E4B: `--disable-legacy-codegen` and the collective/compute overlap (`neuron.COMPILER_FLAGS`; E2B at LNC=1 none, `neuron.COMPILER_FLAGS_BY_LNC`); others none | neuronx-cc flags for the model's graphs (`""` for none). `NEURON_CC_FLAGS`, if set, wins over it. The 26B-A4B at 16 copies of 8 cores (LNC=1, routed 512, fine buckets, pack budget 4,096) with these flags against none: JevBench one question 414 against 381 requests per second, 30 questions 60.0 against 54.5, Typed Decisions 308 against 277; one copy on one device, one pass: 30 questions (6,144-token bucket) 376 against 419 ms, eight packed one-question requests (4,096 bucket) 225 against 251; at 1 x 64 (LNC=2) 30 questions 117 against 120 ms at the median. Each alone, on one device: `--disable-legacy-codegen` -6.5 % and the overlap -3.8 % on the 30-question pass; `-O3` changed nothing. Conformance with these flags (one device, LNC=1): golden up to 8K 0.9935 / 0.0071, Typed 0.985 / 0.0113. E2B and E4B at 16 copies of 4 cores (LNC=2, default buckets), requests per second at the plateau, none against these flags: JevBench 30 questions 325.7 against 360.8 (E2B) and 143.2 against 156.6 (E4B), one question 1,838 against 1,838 and 996 against 1,039, Typed Decisions 1,600 against 1,641 and 776 against 795; one copy of 8 cores, one client, p50: 30 questions 35.4 against 32.4-32.6 ms (E2B) and 67.5-67.6 against 61.1 (E4B), one question and Typed Decisions unchanged (9.8-9.9 against 9.6-9.8 ms, 14.2-14.4 against 14.0-14.4). E4B conformance with them (4 cores): golden up to 8K 1.000 / 0.0017, Typed 0.997 / 0.0032 (accuracy 0.7425). The 12B (2 cores per copy, fine buckets, MLP kernel) and the 31B (4 cores, MLP kernel) lost with them on one copy (30 questions at 8 clients 1.24-1.32 against 1.30-1.36 and 0.95-0.98 against 0.99-1.00, Typed Decisions 5.03-5.19 against 5.43-5.47 for the 31B), and with the overlap alone; `--disable-legacy-codegen` alone was within 2 % there, so they keep none. At LNC=1 (8 cores, one copy, requests per second, none against these flags) E2B lost on 30 questions (17.7-17.8 against 13.9 at 4 clients; one question and Typed Decisions at 8 clients within 3 %), so it compiles with none there; E4B gained (8.5 against 9.1, Typed 44.6-45.0 against 45.8-46.0). |
| `STRANDS_NEURON_CC_OVERLAP` | `0` | `1` passes neuronx-cc's collective/compute overlap option alone, for a checkpoint without its own `STRANDS_NEURON_CC_FLAGS` default. On SDK 2.33 it failed to compile the graphs for states over 4,096 tokens; on 2.34 the 26B-A4B's split-pass graphs compile with it. Ignored when `NEURON_CC_FLAGS` or `STRANDS_NEURON_CC_FLAGS` is set. |
| `STRANDS_NEURON_JOINT_MAX` | `4096` | Longest state, in tokens, packed jointly. Longer states use separate buckets and the NKI flash-attention kernel. |
| `STRANDS_NEURON_NKI_STATE` | `1` | NKI Library `attention_cte` for the state block of long prompts. `0` uses plain PyTorch, which runs out of device memory past about 20K tokens. |
| `STRANDS_NEURON_LAYERS_PER_GRAPH` | `6`; `3` for a mixture of experts on fewer than 16 NeuronCores; with KV-shared layers, all the others | Decoder layers per compiled graph for joint buckets. For the 26B-A4B, 3 is faster on one device (30 questions +7.5 % over 6 at LNC=2 TP4) and 6 from 16 NeuronCores: at its default 1 x 64 (LNC=2, routed 768, default buckets, two runs) JevBench one question 29.1-29.2 vs 27.0 requests per second, 30 questions 6.76 vs 6.50, Typed Decisions at 8 clients 36.1-36.2 vs 34.3; at 1 x 32 27.6-27.7 vs 26.4-26.5, 6.36 vs 6.19-6.20, 36.7-36.8 vs 34.9-35.0; at 1 x 16 24.3-24.7 vs 23.6-23.8, 5.66-5.68 vs 5.54-5.55, 32.3-32.5 vs 31.1-31.2. The 16-to-64-core runs had NKI joint attention on from 4,352 tokens, its default at those layouts (`STRANDS_NEURON_NKI_JOINT_MIN`); with `STRANDS_NEURON_NKI_JOINT=0` there, 6 against 3 is unmeasured. |
| `STRANDS_NEURON_THREADS` | `4` | PyTorch intra-op threads per worker process. Use `1` when several copies share an instance: each worker keeps a vCPU busy while it serves. |
| `STRANDS_NEURON_PORT` | unused | Ignored, kept so that existing commands still run. The workers' process group meets through a file in a private temporary directory and opens no TCP port. |
| `STRANDS_NEURON_BUCKETS` | `default` | `fine`: joint-packing buckets in 256-token steps from 2,048 to 8,192 tokens and 1,024-token steps up to 16,384 (default: 256-token steps from 2,048 to 4,096, then coarser; both 128-token steps below 2,048), for less padding on many-question prompts at the cost of more compiled graphs. |
| `STRANDS_NEURON_ATTN_ROW_SPLIT` | `1` for the 26B-A4B, else `0` | With more NeuronCores than query heads (the 26B-A4B's 16 heads at 32 or 64 cores), each head sits on several cores, which all computed the same attention over every token. With `1`, in joint passes that use PyTorch's attention (below the NKI joint threshold) a head's cores split the tokens into blocks instead: each core runs the query, key and value projection and the attention for its block only (over every token's keys, gathered from the head's other cores), and o_proj is reduce-scattered over the cores of its block. The result is the same up to the order of the sums. At 1 x 64 (LNC=2, routed 1,024, default buckets, one client, same session, off / on / off / on): JevBench 30 questions **105.7 / 83.4 / 105.6 / 83.5 ms** at the median, one question 21.8 / 22.0 / 22.3 / 22.1, Typed Decisions 35.6 / 33.1 / 35.7 / 32.9, and at 8 clients 42.6 / 42.9 / 42.6 / 42.8 requests per second; at 1 x 32 30 questions 108.6 / 94.1, one question 20.5 / 20.7, Typed 41.8 / 37.8 ms; at 1 x 16 and below (no head on more than one core) nothing changes. With `STRANDS_NEURON_EXPERT_SPLIT=2` too, 30 questions at 1 x 64 take 77.5 ms. Golden up to 8K 0.9954 / 0.0066, Typed 0.987 / 0.0117 (accuracy 0.7565) against float32. New graphs (compile once). |
| `STRANDS_NEURON_ATTN_ROW_SPLIT_MIN` | `512` | The shortest joint pass, in tokens, that splits its rows: on shorter ones gathering the keys and values costs more than the attention saved (1 x 32, one question: 21.5 against 20.8 ms with every pass split). |
| `STRANDS_NEURON_MOE_GATHER_ONCE` | `1` for the 26B-A4B, else `0` | For a mixture of experts over several NeuronCores: the dense MLP and the experts each take the layer's rows under their own norm (`pre_feedforward_layernorm`, `_2`), and both normed copies were all-gathered, [T, 2D]. With `1` the two norms' weights are folded into the dense MLP's and the experts' gate/up rows when the weights load, so one normed copy [T, D] is gathered and both take it: half the bytes of the largest gather but one. The result differs only by the bf16 rounding of the folded weights. Same session, LNC=2, routed 1,024, default buckets, one client, p50 ms, off / on / off / on: 1 x 64 JevBench 30 questions **83.5 / 77.5 / 83.5-83.9 / 77.5** (95th percentile 225 / 199 ms), one question 21.7 / 21.0 / 21.9 / 21.0, Typed Decisions 33.2 / 32.0 / 33.3 / 31.9, and at 8 clients 43.1 / 44.8 / 43.0 / 44.8 requests per second; 1 x 32 30 questions 94.4 / 90.3 / 94.1, one question 20.7 / 19.5 / 20.8, Typed 37.9 / 37.0 / 37.9 (39.7 / 40.6 / 39.7 requests per second); 1 x 16 30 questions 119.9 / 116.5, one question 23.8 / 23.1, Typed 42.3 / 41.1 (37.3 / 38.5). 16 copies of 8 cores (LNC=1, routed 512, fine buckets, placed by a load table), requests per second at the plateau: JevBench one question 491.0 / 501.3 / 491.0, 30 questions 74.4 / 76.4 / 74.5, Typed 361.6 / 372.1 / 360.6. Golden up to 8K 0.9945 / 0.0074, Typed 0.9865 / 0.0119 (accuracy 0.7545) against float32 at 1 x 64; 0.9935 / 0.0074 and 0.9865 / 0.0114 (0.757) at 8 cores, LNC=1. Gathering the routes as extra columns of the same rows instead was slower on long passes (the slices out of the gathered rows cost more than the second gather). New graphs (compile once). |
| `STRANDS_NEURON_MLP_KERNEL` | `0` | `1` runs each layer's MLP in the NKI Library's `mlp` kernel on buckets of at least `STRANDS_NEURON_MLP_KERNEL_MIN` tokens. It is faster on long prompts and slower on short ones. A mixture of experts ignores it. |
| `STRANDS_NEURON_MLP_KERNEL_MIN` | `2048` | Smallest bucket, in tokens, that uses the MLP kernel when it is on. Shorter buckets keep the PyTorch MLP. |
| `STRANDS_NEURON_MMAP_THRESHOLD` | `1048576` | glibc's mmap threshold, in bytes, in each rank process, fixed before the rank imports torch-neuronx and the Neuron runtime loads (`0`: glibc's default, which rises to 32 MiB as the process runs). `0` or 4,096 to 33,554,432 (4 KiB to 32 MiB, glibc's range); the server refuses to start with another value. `NeuronBackend` built directly takes the same 1 MiB default (option `mmap_threshold`). Each graph a rank loads leaves the runtime's DMA descriptor rings and collective contexts in host memory; with glibc's default most of those pages end up resident, with a fixed threshold the untouched ones don't. E4B, 4 cores, LNC=2, packing off, after JevBench 1 and 30 questions and Typed Decisions: 17.9 GB per rank with the default, 8.2 GB with `1048576`; E2B 15.3 and 6.9 GB; with the default features (packing's warm-up to 4,096 tokens) E4B 31.8 and 12.8 GB, E2B 27.5 and 11.4 GB; requests per second unchanged (41.6 / 7.51 / 39.9 vs 41.7 / 7.53 / 40.1 for E4B at 8 clients). That is what lets 16 copies of E2B or E4B on a trn2.48xlarge run at the default pack budget (`STRANDS_NEURON_PACK_MAX_TOKENS`), and E4B at LNC=1 on 8 cores fit a trn2.3xlarge (8.8 GB per rank). |
| `STRANDS_NEURON_HOST_BLAS_THREADS` | `1` | BLAS threads for the readout's matmul on the host (`[rows, hidden] x [hidden, 255]`). The cap holds only while that matmul runs, so the rest of a process that builds the backend in-process keeps numpy's own pool. It applies to every checkpoint: the readout is the same shape for all of them, and one thread does it in well under a millisecond. `0` leaves numpy's default (one thread per vCPU), which slows several copies on one instance. Needs `threadpoolctl` 3.6 or later (the `neuron` extra); without it the pool is left as is and the server logs a warning once. |
| `STRANDS_NEURON_MOE_ROUTED` | `0` (off) | For a mixture of experts: packed prompts of at least this many tokens run each local expert on its routed tokens only, with an NKI kernel, instead of every expert on every token. The kernel gathers each next 128-token chunk and adds each previous chunk's rows while it computes, and loads the next expert's gate/up weights during the current one. One rank of the 26B-A4B, one call, p50 ms (random top 8; the dense-masked path in brackets): 16 local experts at LNC=1 0.95 at 512 tokens (1.62), 0.99 at 1,280 (4.04), 2.26 at 6,144 (18.4); 32 experts at LNC=2 1.46 at 512 (1.74), 1.37 at 1,280 (4.23); 2 experts (1 x 64) 0.32 at 1,024 (0.33), 0.40 at 2,048 (0.51). So the routed kernel wins from about 512 tokens on one device at either LNC, and from about 1,024 at 64 ranks. Use `512` at LNC=1 and `768` at LNC=2 on one device: at 16 copies of 8 cores (LNC=1, fine buckets) routed from 256 serves the same as from 512 (JevBench one question 478 against 472 requests per second, Typed Decisions 342 both). At 1 x 64 (LNC=2) `1024`, `2048` and `768` give the same 30-question median (105.7-105.8 ms, against 111.2 with the dense path); `768` costs Typed Decisions 36.7 against 35.2-35.4 ms, so use `1024` or more there. |
| `STRANDS_NEURON_EXPERT_LOAD` | unset (contiguous) | For a mixture of experts: a JSON file of each MoE layer's per-expert share of routed tokens (`tools/neuron/expert_load.py CHECKPOINT REQUESTS.jsonl OUT.json` routes real requests through the decoder on the host and writes one). Each layer's experts then go to the ranks by that load (greedy, the heaviest first to the least-loaded rank) instead of in contiguous ranges, so the ranks reach the reduce-scatter after the experts closer together. The same graphs, and the same result up to the order of the reduction's terms. The 26B-A4B's routing is skewed (a layer's busiest expert takes 7-9 % of its tokens; the busiest of 8 ranks holds 1.5-1.6x the mean's 128-token chunks), and each rank's time before that reduce-scatter grows with its experts' chunks (27 us each at LNC=1), so the other ranks wait. With a load from 384 Typed Decisions training requests, one device (fine buckets, routed experts, each arm on the same compile cache): LNC=1 TP8 JevBench one question at 8 clients 27.99 against 27.04-27.45 requests per second, 30 questions 4.67 against 4.50-4.51, Typed Decisions 22.08 against 20.89-21.41, 30 questions at one client p50 200.8 against 207.4-207.8 ms; LNC=2 TP4 27.50 against 26.83-26.95, 4.79 against 4.66-4.69, 22.13 against 21.20-21.29, 202.7 against 206.9-207.6 ms. Traffic far from the load's requests gains less. Golden up to 8K 0.9926 / 0.0070, Typed 0.9865 / 0.0117 against float32 (LNC=1). |
| `STRANDS_NEURON_EXPERT_SPLIT` | `0` | With `STRANDS_NEURON_EXPERT_LOAD`: this many more expert slots per rank, each holding a part of one of the busiest experts (part j of an n-part expert runs on the tokens whose index modulo n is j, each part on another rank). Where a rank holds few experts, one busy expert is most of its load and placement alone can't even the ranks out: at the 26B-A4B's 1 x 64 (2 experts per rank) placement moves JevBench 30 questions only from 106.0 to 104.7 ms at the median. With `2` (4 slots per rank; the slots must split over the logical core's physical cores, so even at LNC=2), same session, control / split / control: 30 questions **105.8 / 100.2 / 105.9 ms**, Typed Decisions at 8 clients 42.7 / 43.3 / 42.6 requests per second, but one question 22.3 / 23.9 / 22.5 ms and Typed at one client 35.9 / 38.0 / 35.9 ms (passes below `STRANDS_NEURON_MOE_ROUTED` run the dense-masked experts over twice the slots; routing them from 256 tokens instead gives 25.7 ms). So it suits many-question latency at 64 cores; at 8 or 4 ranks it adds nothing over placement. New graphs (compile once). |
| `STRANDS_NEURON_EXPERT_SPLIT_MIN` | `2048` | With `STRANDS_NEURON_EXPERT_SPLIT`: the shortest pass, in tokens, that runs the split. A rank's first slots hold the first part of distinct experts, every expert once over the ranks, so a shorter pass runs only those, each expert on all its tokens, and costs what it did without the split. `0` splits every pass. At 1 x 64 (LNC=2, routed 1,024, default buckets, one client, same session): split 2 from 2,048 tokens against no split, JevBench one question 22.2 against 21.7-22.2 ms at the median, 30 questions **77.6-77.9 against 83.5-83.8**, Typed Decisions 33.6 against 33.0-33.3, and at 8 clients 44.5 against 42.9-43.6 requests per second (with every pass split: one question 23.6, Typed 35.2 ms). |
| `STRANDS_NEURON_MOE_ROUTED_LEAN` | `1` | With `STRANDS_NEURON_MOE_ROUTED`: the routed-experts kernel takes `find_nonzero_indices`' outputs as they are (token ids with -1 in the unused slots, the token counts, the routing weights flat) and handles the padding itself, instead of the torch glue building padded tables first; it also loads the first experts' weights before it zeroes the partial sums. The same result. One rank of the 26B-A4B, one call, p50 ms, off / on / off: 16 local experts at LNC=1 -0.7..-1.8 % at 1,280-3,840 tokens, +0.2..+0.4 % at 6,144; 32 at LNC=2 -2..-4 % from 2,048, +1..+2 % at 1,280. One copy of 8 cores (LNC=1, routed 512, fine buckets, placed by a load table), requests per second, off / on / off: JevBench 30 questions at 4 clients 5.30 / 5.33 / 5.33, one question at 8 clients 28.49 / 28.46 / 28.39, Typed Decisions at 8 clients 23.68 / 23.98 / 23.74. `0`: the padded tables. |
| `STRANDS_NEURON_MOE_ROUTED_MAX_WORLD` | `0` (no limit) | From this many NeuronCores a mixture of experts keeps the dense-masked experts whatever `STRANDS_NEURON_MOE_ROUTED` says. With the routed kernel's pipelined chunks the routed path is faster at every layout measured, so there is no default limit. At the 26B-A4B's default 1 x 64 (LNC=2, routed from 1,024 tokens against off): JevBench 30 questions 105.7 against 111.1-111.3 ms at the median, one question 21.6 against 21.9-22.1, Typed Decisions 35.4 against 35.1-35.3, and 42.6 against 37.4 requests per second at 8 clients (golden up to 8K 0.9945 / 0.0066, Typed 0.987 / 0.0115 against float32); at 1 x 32 (routed 768) 108.6 against 136.2, 20.8 against 20.9, 40.7 against 42.8. (Before the pipelining, 1 x 64 lost with the routed kernel: 30 questions 120.2-120.7 against 110.7-110.8, Typed 40.6-40.8 against 35.0, which is why this limit was 64.) |
| `STRANDS_NEURON_NKI_JOINT` | `1` for the v2 checkpoints (E2B, E4B, 12B, 26B-A4B, 31B), else `0`; E2B at LNC=1 off | The questions' attention (all of a jointly packed pass's) in NKI: the NKI Library's `attention_cte` over the state's keys, then a kernel over each question's own keys, instead of a `[T, T]` score matrix with most of it masked. JevBench 30 questions, one copy: 26B-A4B on one trn2 device about 7 % (LNC=1, 8 cores) to 10 % (LNC=2, 4 cores) more requests per second; 31B +18 % at 16 cores (LNC=2) and +6 % at 8 cores (LNC=1); from 4,352 tokens (their `STRANDS_NEURON_NKI_JOINT_MIN`), E2B +9 % (8 cores, LNC=2) / +22 % (4 cores), E4B +10 % / +20 %, the 12B +12 % at 16 cores and +15 % at 4; one question unchanged. With one query head per core at LNC=2 (a 16-head model at 16 cores, an 8-head one at 8), the kernel splits the query tiles over the two physical cores instead of the heads. That is how it runs at the 26B-A4B's layouts of 16, 32 and 64 cores (its default; 16 query heads, so one per rank) and the 31B's of 32: before the tile split it turned itself off there. Those layouts were measured with it (`STRANDS_NEURON_NKI_JOINT_MIN` row), and so were one device and the 31B at 16 cores. `0` uses PyTorch. On by default only for the checkpoints it was measured on (their `decision_config.json` base model); `1` turns it on for others. |
| `STRANDS_NEURON_NKI_JOINT_MIN` | `2048` at LNC=1, `3072` at LNC=2; E2B, E4B and the 12B `4352` (E2B at LNC=1: off); the 26B-A4B and the 31B `4352` where a rank has one query head | Smallest pass, in tokens, that uses that kernel. Shorter passes keep PyTorch's attention, which is faster there. A checkpoint whose passes just above the default measured slower with the kernel has its own threshold (`neuron.NKI_JOINT_MIN`, by base model, so a fine-tune of it gets it too), and `neuron.NKI_JOINT_MIN_TILE_SPLIT` gives one only for the layouts where a rank has one query head and the kernel splits its query tiles over the physical cores. The 26B-A4B and the 31B take 4,352 there. Measured with LNC=2, default buckets, routed 768, one copy; JevBench 30 questions at 1 client and Typed Decisions at 8 clients (packed), requests per second, kernel off / from 3,072 / from 4,352: the 26B-A4B at 16 cores 5.00 / 5.26 / 5.54-5.56 and 30.9 / 28.9 / 31.0-31.1; at 32 cores 5.51 / 5.81 / 6.12 and 34.8 / 32.4 / 34.7; at 64 (its default) 5.87 / 6.18 / 6.50 and 34.3 / 32.1 / 34.3; the 31B at 32 cores 3.44-3.45 / 3.54-3.55 / 3.87-3.89 and 20.5-20.6 / 20.6 / 20.4-20.6. So from 3,072 the kernel cost packed Typed Decisions 6-7 % on the 26B-A4B, and from 4,352 Typed is unchanged and 30 questions gain 6-12 %. JevBench one question is within 2 % in every arm. Where the heads divide, the default stays: on one device the 26B-A4B lost with 4,352 (4 cores, LNC=2: Typed 14.7 vs 15.3, one question at 8 clients 18.2 vs 19.3; 8 cores, LNC=1: 16.2 vs 17.5, 20.2 vs 22.2), the 31B on one device and at 16 cores was the same either way. E2B, E4B and the 12B have one or two query heads per core, and from 3,072 tokens the kernel cost packed Typed Decisions 13-27 % at 8 clients (E2B and E4B at 8 and 4 cores, the 12B at 16); from 4,352 it is neutral there. The 31B at 64 cores also has one query head per rank, so it takes 4,352 too; that layout is unmeasured. At LNC=1 a checkpoint can have its own value (`neuron.NKI_JOINT_MIN_BY_LNC`; `0` turns the kernel off). E2B on one device at LNC=1 (8 cores, packing and vision on), kernel from 2,048 tokens against off: packed Typed Decisions at 8 clients 77.7 vs 88.7 requests per second, 30 questions 13.8 vs 14.3, one question at 8 clients 97.2 vs 98.0, so it is off there; 4,352 was not measured at that layout. E4B at LNC=1 has no throughput comparison with the kernel on and off (8 cores ran out of host memory then), and the 12B at LNC=1 (8 cores) measured 4,352 at least as fast as off (Typed at 8 clients 12.7 vs 12.5, 30 questions 2.38 vs 2.13), so both keep 4,352. A value set in this variable, or `STRANDS_NEURON_NKI_JOINT` set either way, applies at every LNC. |
| `STRANDS_NEURON_NKI_STATE_KEYS` | `512,4096` for the 26B-A4B at 8 cores, LNC=1, the 31B at 4 cores and the 12B at 2 (LNC=2); else none | A ladder of key counts for NKI joint attention's `attention_cte` (`STRANDS_NEURON_NKI_JOINT`). A packed pass then lays out every request's state first, then every request's questions (each question still sees its own request's state and itself), and `attention_cte` runs over the smallest step that holds all the states, instead of every key of the pass; the questions' kernel is unchanged. Each step is its own graphs per bucket (compiled and loaded at start with the pack warm-up), one per layer: as blocks of layers (`STRANDS_NEURON_LAYERS_PER_GRAPH`), the steps' instructions and DMA rings don't fit a NeuronCore's device memory with every bucket loaded. The 26B-A4B at 8 cores, LNC=1 (routed 512, fine buckets, placed by a load table), per pass p50 ms, off / `512,1024,2048,4096`: JevBench 30 questions 134.0 / 126.1 (2,304 tokens), 188.8 / 173.2 (3,840), 317.3 / 292.6 (6,400); two of them 326.4 / 280.3; eight Typed Decisions 312.1 / 267.9; one question unchanged. That ladder ran out of device memory at start (from the 6,400-token bucket at 3 layers per graph, by 8,192 at one), so the default is `512,4096`: one copy, same session, requests per second, off / on / off: 30 questions at 4 clients 4.82 / 5.29 / 4.82, one question at 8 clients 28.45 / 28.73 / 28.08, Typed Decisions at 8 clients 22.86 / 23.92 / 22.45; 16 copies of 8 cores at the plateau, off / on / off: 30 questions 76.6 / 84.0 / 76.6, one question 501.3 / 501.3 / 497.8, Typed 371.0 / 400.0 / 372.1. Golden up to 8K 0.9935 / 0.0074, Typed 0.9855 / 0.0113 (accuracy 0.7575) against float32 at 8 cores. The 31B at 16 copies of 4 cores (LNC=2, `STRANDS_NEURON_MLP_KERNEL=1`), requests per second at the plateau, off / `512,4096`: 30 questions 15.08 / 15.99 (at one client per copy 14.37 / 15.29), one question 117.8 / 117.4, Typed Decisions 82.4 / 82.4; the 12B at 32 copies of 2 cores (fine buckets, MLP kernel) 41.4 / 42.3 (39.7 / 40.8), 331.9 / 326.6, 217.9 / 218.2. Golden up to 8K, Typed against the references (accuracy), one copy with it: the 31B 0.9982 / 0.0019, 0.996 / 0.0049 (0.761); the 12B 0.9963 / 0.0030, 0.994 / 0.0068 (0.7385). Device memory per core at the end of the warm-up, off / on: the 31B 20.1 / 19.5 GB, the 12B 17.2 / 15.8. E2B and E4B at 4 cores (LNC=2, with the compiler flags) lost 1-3 % with it on one copy (E2B 30 questions at 4 clients 22.4-22.8 against 23.0-23.1, Typed Decisions 109.3-109.6 against 112.2-112.8), so they keep none. Not measured at other layouts, so off there; `0` turns it off. |
| `STRANDS_NEURON_MAX_REQUESTS_PER_PASS` | `8` for the v2 checkpoints, else `1` | Cross-request packing: up to this many queued text requests share one device pass, each request's questions seeing only its own state and themselves (answers equal to their own pass's up to bf16 rounding). A pass costs about the same whatever is packed into its bucket, so short requests under concurrency gain most: one trn2 device, 26B-A4B, 8 closed-loop clients, JevBench 1 question +49 % (LNC=1) / +51 % (LNC=2) requests per second and Typed Decisions +43 %; 1-2 clients and 30-question requests unchanged. With packing on, a model checkpoint's `--max-concurrency` defaults to twice this. A queued request waits at most `--queue-timeout` in all (503 after it), also while a request that runs alone holds the device: the packer takes requests from the queue only once it has the device. Requests fail at once when the server shuts down, those in a running pass too. `1` turns it off; on by default only for the checkpoints it was measured on. At 8 clients, same session, against packing off: E2B (8 cores, LNC=2) one question 148 vs 80 requests per second, Typed Decisions 142 vs 77; E4B 85 vs 47 and 69 vs 45; the 12B at 16 cores (2,048-token passes) 40 vs 29 and 33 vs 26. The 31B and the 12B pack into 2,048-token passes (`STRANDS_NEURON_PACK_MAX_TOKENS`): its pass time grows with tokens faster than the 26B-A4B's, and at 4,096 it lost 6-20 % on Typed Decisions at 8 clients on one device. At 2,048, against packing off, same session: 16 cores (LNC=2) Typed Decisions 8 clients 16.6 vs 14.4 requests per second, one question 8 clients 20.1 vs 16.2; one device at LNC=2 (4 cores) 5.71 vs 5.72 and 7.4 vs 6.1; at LNC=1 (8 cores) 5.43 vs 5.49 and 7.49 vs 6.59. |
| `STRANDS_NEURON_PACK_MAX_TOKENS` | `4096`; the 12B and the 31B `2048`; the 26B-A4B `8192` | Most tokens of one packed pass, at most the largest joint bucket (16,384; with packing on the backend refuses a larger value at start-up). Requests longer than this (or past `STRANDS_NEURON_JOINT_MAX`, or with images) run alone. Packing's warm-up loads every bucket up to this budget, and each loaded graph holds host memory in every rank (`STRANDS_NEURON_MMAP_THRESHOLD`). 16 copies of 4 cores on one trn2.48xlarge (2 TB) run E2B and E4B at the default `4096`: at the plateau, E4B 1 q 639, 30 q 134, Typed 653 requests per second, at most 833 GB of host memory in use (packing off: 584 / 111 / 565); E2B 1 q 1,064, 30 q 302, Typed 1,209 (packing off: 962 / 232 / 980), at most 746 GB. The 26B-A4B at 16 copies of 8 cores (LNC=1, routed 512, fine buckets, the compiler flags below): JevBench 30 questions 63.3 requests per second at `8192` against 60.0 at `4096` (short 30-question requests now share a pass), one question 419 against 414, Typed Decisions 304 against 308. Packed against alone in the same bucket at `8192` (golden lines up to 8K, groups of 8): mean \|dp\| 0.0042, at most 0.078, 5 top-1 flips, each within 0.045 of a tie. |
| `STRANDS_NEURON_PACK_WAIT_MS` | `0` | How long the first queued request waits for others to join its pass. `0` takes what is already queued. |
| `STRANDS_NEURON_PACK_WARM` | `1` unless `STRANDS_NEURON_WARM=none` | With packing on, compile (or load) every joint bucket up to `STRANDS_NEURON_PACK_MAX_TOKENS` at load: a packed pass lands in buckets its requests alone don't reach. 26B-A4B, 4 cores, fine buckets: it adds about 90 s to a start from a warm compile cache (120 -> 211 s) and about 20 minutes to a cold one (656 -> 1,908 s); without it, the first 224 requests at 8 clients took 76 s instead of 12 s from a warm cache (p95 13 s) and 47 minutes from a cold one, compiling or loading those buckets mid-request. `0` skips it. The 31B at 16 cores (LNC=2, default buckets), from a warm compile cache: about 110 s more per start (324 s against 214 s to `/health` with packing off, measured with other jobs on the node, so both are upper bounds). |
| `STRANDS_NEURON_VISION` | `1` for the v2 checkpoints, else `0` | `0` leaves out the vision tower: image requests get 422 (NO_VISION). `1` loads it when the checkpoint's `decision_config.json` takes images and its weights have the tower; otherwise the server starts without it and warns why. Heads and MLP columns that don't divide `STRANDS_NEURON_TP` split over gcd(n, TP) groups of cores; clipped linears (`use_clipped_linears`) are clamped as transformers clamps them. With it, each image is padded to 2,520 patches (280 soft tokens) and encoded before the pass: about 60-80 ms per image on 8 NeuronCores (26B-A4B). The 12B's image processor (`Gemma4UnifiedImageProcessor`) needs `torchvision`, which the `neuron` extra doesn't install and the Neuron SDK 2.34 container doesn't ship: without it the 12B starts with images off and logs a warning (install it as above). Text throughput with the tower loaded, against one run with `0` (same session, packing on), JevBench one and 30 questions and Typed Decisions at 1 and 8 clients: at LNC=2 (E2B and E4B at 8 and 4 cores, the 12B at 16 and 4) the run without it was inside the two runs with it or within 2.3 % of them, except E4B at 4 cores one question at 1 client, 4 % faster without it (38.7 vs 36.2-37.1 requests per second), and two E2B cells 5-11 % slower without it; E2B at LNC=1 (8 cores, one run each) was 2-9 % slower with it (one question at 1 and 8 clients 48.9 / 97.2 vs 53.9 / 102.1, Typed 47.4 / 77.7 vs 51.0 / 79.5); E4B and the 12B at LNC=1 are unmeasured. |

## Flags worth knowing

- `--vision` loads the vision tower on the v1 Qwen3.5 checkpoint so requests
  may carry base64 `images`. v2 Gemma 4 models accept images without this
  flag. See [designs/images](../designs/images.md).
- `--max-concurrency N` caps in-flight requests. With v1 batching it bounds
  how many requests can wait for or use the micro-batcher; v2 checkpoints
  bound concurrent backend calls and return 503 after `--queue-timeout`.
- `--max-batch N` sets both the per-request question budget and the v1
  cross-request row budget.
- `--batching` and `--no-batching` control v1 cross-request batching. It is
  on by default for v1 CUDA checkpoints and off for other devices and v2.
- `--batch-wait-ms N` lets a v1 request wait up to N milliseconds for other
  queued requests. The default, 0, takes only requests already queued.
- `--no-batch-tune` skips the v1 CUDA startup profiling run.
- `--device-map auto` splits a model across multiple GPUs when one is not
  enough.
- `--quantization 4bit` or `8bit` loads a v2 model's linear layers in 4 or 8
  bits with bitsandbytes, on `--device cuda`
  (`pip install "strands-decider[quantization]"`). The weights take about a
  third or a half of the bfloat16 memory, and the probabilities change a
  little. It saves memory, not time: a request takes about 1.2 times as long
  as in bfloat16 in 4 bits, and about 2.2 times in 8 bits. Measurements are in
  [issue 172](https://github.com/strands-labs/strands-decider/issues/172).

## Shared-prefix cache

Asking several questions about the same state is nearly free because the
server encodes the state once and reuses the hidden representation for every
question in the request. For low-latency decisions, pack related questions
into a single POST rather than opening several.

## Cross-request batching

On CUDA, v1 text checkpoints batch rows from concurrent requests into shared,
right-padded forwards. One worker owns the device. Each forward stays within
`--max-batch` rows and `--max-batch-tokens` padded tokens, or 16,384 tokens
when the token cap is unset. Requests with several questions still use the
shared-prefix path alone.

At startup, v1 CUDA serving profiles 1, 2, 4, and larger row counts at 256,
1,024, and 4,096 tokens. It stops when a forward runs out of memory and keeps
the fastest row count for each width. `--no-batch-tune` skips the profiling
run. `/health` reports the budgets, tuned caps, cycles, requests, and largest
number of requests in one cycle.

On one L40S, the v1 `strands-decider-2B-qwen3.5-v1-2610` checkpoint with 32
requests in flight served 49.1 decisions/s at 256 tokens, versus 6.4 without
batching. It served 7.77 versus 3.03 at 1,024 tokens and 3.20 versus 1.07 at
4,096 tokens. Tuned and unbatched serving selected the same answer on 99.58%
of 1,895 decision prompts; the differences were near ties. Batching can reduce
throughput when one request already fills the GPU, so use `--no-batching` for
that workload.

The v2 `DecisionEngine` keeps its existing bounded-concurrency path and does
not use this v1 row batcher. Passing `--batching`, `--batch-tune`, or a nonzero
`--batch-wait-ms` for a v2 checkpoint fails before the listener starts instead
of silently ignoring the setting.

## vLLM serving path

On Linux + NVIDIA, the `[vllm]` extra installs a second entry point,
`strands-decider serve-vllm`, that runs the same checkpoint on stock
vLLM 0.34 instead of the default `DecisionEngine` / transformers backend.
The HTTP API is identical — same `POST /v1/systemone`, same response
shape — so clients do not change.

```bash
pip install "strands-decider[vllm]"
strands-decider serve-vllm StrandsAgents/strands-decider-E2B-gemma4-v2-2611 --port 8000
```

What this path gives you over the default server:

- Paged KV cache with cross-request prefix caching keyed on the state
  digest, so the shared prefix is reused across unrelated requests, not
  just across questions inside one request.
- vLLM's continuous scheduler, so throughput under concurrent load is
  bounded by the scheduler rather than a single worker.
- Same answer and confidence as the transformers backend — the readout
  head and prefix-bidirectional attention mask are installed in vLLM by
  a plugin (gated by `STRANDS_DECIDER_VLLM_PLUGIN=1`, which the CLI sets
  for you).

### Flags worth knowing

The vLLM path has its own flag surface; it does not share `--device`,
`--batching`, `--quantization`, or the v1 batcher flags with the default
`serve`.

- `--revision REV` pins the checkpoint revision.
- `--host`, `--port` set the bind address (loopback by default — a wider
  bind prints a warning because the server has no authentication).
- `--served-model-name NAME` names the model in responses and logs.
- `--max-length N` caps the input tokens the server will accept
  (`state` + each `questions[*].instructions` tokenized). vLLM
  pre-allocates its KV cache sized for `N + 1`, so lowering it is the
  main way to fit a bigger model on a smaller GPU. Defaults to the
  checkpoint's `decision_config.max_length_validated`. For 31B on one
  80 GB H100, pass `--max-length 8192`.
- `--max-num-batched-tokens N` caps tokens per scheduler step. Must be
  `>= --max-length + 1`; defaults to `--max-length + 1`.
- `--max-num-seqs N` caps the number of sequences vLLM schedules
  concurrently. Smaller values trade throughput for lower per-request
  tail latency.
- `--gpu-memory-utilization FRAC` is the fraction of each GPU's HBM
  vLLM claims for weights, activations, and KV cache (default `0.90`).
  Raise toward `0.95` if you need a few more GB of KV on a tight model;
  don't go to `1.0` without headroom for activation spikes.
- `--limit-concurrency N` caps in-flight HTTP requests at the FastAPI
  layer (default 128). Returns 503 once the ceiling is hit.

What is not a flag yet:

- No `--tensor-parallel-size` / `--data-parallel-size` (see #202).
- No `--vision` or `--device` — vLLM picks the one CUDA device it sees,
  and images are refused (see #203).

### GPUs

vLLM picks FlashAttention on Hopper (H100, H200) and Triton attention on
Ampere (A10G) and Ada (L40S). Both backends go through the same
prefix-bidirectional split, so the server returns the same answers on
either. Pass `--attention-backend TRITON_ATTN` to force Triton on Hopper.
Other backends (xFormers, FlashInfer, …) are refused at startup.

Tested combinations so far:

- **H100:** E2B, E4B, 26B-A4B, 31B (with `--max-length 8192`).
- **L40S (48 GB):** E2B, E4B.
- **A10G (24 GB):** E2B. E4B does not fit at the default
  `--max-length`; lower it to serve E4B on 24 GB.

See [designs/vllm-inference-flow](../designs/vllm-inference-flow.md) for
how a request moves through the plugin, how the EngineCore patch makes
prefix-bidirectional attention safe for prefix caching, and what
`_check_config` refuses.

## Deeper reading

- [designs/inference](../designs/inference.md) — full operator reference,
  calibration notes, and Mac/MLX kernel details.
- [designs/vllm-inference-flow](../designs/vllm-inference-flow.md) —
  vLLM path: plugin opt-in, request shaping, EngineCore patch, readout.
- [Deployment](deployment/local.md) — local, SageMaker, Lambda, and other hosting targets.
