# Serving a fine-tuned LLM on GKE (CPU-only) with KServe

Final project for *Ingeniería de Modelos* (Máster en IA, ICAI, 2026-2027). The goal is to replace the generic
`google/gemma-1.1-2b-it` model of the reference repository with our own fine-tuned model and serve it with
KServe (`huggingfaceserver`, `--backend=huggingface`) on a GKE cluster that has no GPUs.

- Reference repository: <https://github.com/juanviz/im-k8s-kserve-gemma1-1-2-b-vllm>
- Deployment: GitHub Actions, on every push to `main`
- Team: Raquel Fernández, Matteo Ferrari, Teresa X. Garvía and Isabel V. Morell

> Status: work in progress. Sections marked TODO are filled in as each phase is finished.

## Repository layout

| Path | Purpose |
|---|---|
| `k8s/InferenceService.yaml` | Final CPU-only manifest (TODO: link once adapted) |
| `k8s/Secret.yaml` | Hugging Face token secret with placeholder values only |
| `.github/workflows/deploy.yml` | Authenticates to GCP and applies the manifests |
| `scripts/curl_test.sh` | Single request to the OpenAI-compatible endpoint |
| `scripts/benchmark.py` | Latency and tokens/s benchmark (standard library only) |
| `scripts/prompts.json` | Domain prompts used for the tests and the benchmark |

## 1. Model

- Merged model on the Hugging Face Hub: <https://huggingface.co/tgarviagallego/qwen3-0.6b-dgm-arca-merged>
- LoRA adapter it comes from: <https://huggingface.co/raquelfes11/dgm-arca-sft-lora>
- Base model: `Qwen/Qwen3-0.6B`
- Fine-tuning: supervised fine-tuning (SFT) with LoRA, rank 16, alpha 32, dropout 0.05, applied to
  `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`.
- Domain: TODO (confirm) educational assistant for nursing medication calculations (infusion rates,
  dilutions, dose by weight), answering in Spanish.
- Training data and hyperparameters: TODO (dataset size, epochs, learning rate, hardware).
- The adapter was merged into the base weights with `merge_and_unload()` and uploaded together with the
  tokenizer, so the repository contains `config.json`, the `.safetensors` weights and the tokenizer files.

## 2. Deployment evidence

### `kubectl get isvc`

```text
$ kubectl get isvc -n kserve-test
NAME             URL                                                        READY   PREV   LATEST   PREVROLLEDOUTREVISION   LATESTREADYREVISION              AGE
qwen3-dgm-arca   http://qwen3-dgm-arca.kserve-test.35.239.43.242.sslip.io   True           100                              qwen3-dgm-arca-predictor-00001   67m
```

### `kubectl top pod`

Idle (model loaded, no traffic), and the peak seen while the benchmark was running (sampled every few
seconds with `kubectl top pod --containers`):

| State | CPU | Memory |
|---|---|---|
| Idle | 3m | ~3.1 GiB |
| Benchmark (average) | ~1.1 cores (max 1.2) | ~3.3 GiB (peak 3329Mi) |
| Requested / limit | 4 CPU | 8Gi |

### Google Monitoring dashboard

Container `kserve-container` in namespace `kserve-test`, time zone UTC+1. Inference ran from 11:19 to
11:47 (sequential phase 11:19-11:33, concurrent phase 11:33-11:47). Before the benchmark the pod only
loaded the model and then stayed idle.

![CPU usage](docs/img/monitoring_cpu.png)

![Memory usage](docs/img/monitoring_memory.png)

CPU settles around 1.0-1.3 cores during the whole benchmark (the peak near 11:18 is the model loading at
startup) and falls to almost zero as soon as it ends. Memory jumps to ~3 GiB when the model is loaded and
then stays flat at ~3.2 GiB, so inference adds very little on top of the weights.

## 3. Inference evidence

Request (see `scripts/curl_test.sh`):

```bash
curl -s "http://$INFERENCE_URL/openai/v1/chat/completions" \
  -H "Host: $SERVICE_HOSTNAME" -H "Content-Type: application/json" \
  -d '{"model": "qwen3-dgm-arca", "max_tokens": 512, "temperature": 0.2,
       "messages": [{"role": "user", "content": "<dose-by-weight prompt from scripts/prompts.json>"}]}'
```

Prompt (translated): a patient weighs 70 kg and is prescribed 10 mg/kg; the vial contains 500 mg in 5 mL;
how many mg and how many mL are needed? Response from the fine-tuned model (answer is correct, 700 mg
and 7 mL; the `<think>` block is Qwen3 reasoning, which the model writes in Spanish):

```text
<think>
Vale, voy a resolverlo paso a paso. Primero, el paciente pesa 70 kg y se necesita 10 mg por kilogramo.
Entonces, calculo la dosis total multiplicando 10 mg/kg por 70 kg. Eso sería 10 * 70 = 700 mg.
Ahora, la ampolla tiene 500 mg en 5 mL. [...] 700/500 = 1.4, y 1.4 * 5 = 7 mL.
[...]
</think>

La dosis a administrar es **700 mg** y la cantidad de **7 mL**.
```

The model answers in Spanish, uses the domain procedure (dose, then volume from the vial concentration)
and gets the right result on the three calculation prompts that finished (dose, infusion rate 125 mL/h,
dilution 10 mg/mL). Full responses are in `benchmark_results.json`.

## 4. Benchmark

Command:

```bash
python3 scripts/benchmark.py --url <URL> --host <HOSTNAME> --model qwen3-dgm-arca \
  --runs 2 --concurrency 2 --max-tokens 512
```

The script sends five Spanish prompts from `scripts/prompts.json` (dose by weight, infusion rate, dilution,
drip rate and one conceptual question), twice each, with streaming enabled. It reports total latency, time
to first token (TTFT), generated tokens and tokens per second. Ten requests per phase,
`max_tokens=512`, temperature 0.2.

| Phase | Latency, mean (s) | Latency, max (s) | TTFT (s) | Tokens/s (decode, per request) | Tokens/s (total) |
|---|---|---|---|---|---|
| Sequential | 84.3 | 106.4 | 1.0 | 2.89 | 2.86 |
| Concurrent (x2) | 155.3 | 204.0 | 73.7 | 2.77 | 2.78 |

Total tokens/s is the generated tokens divided by the wall-clock time of the phase. Token counts come from
the number of streamed chunks (the server did not return `usage` in the stream), so they are approximate.
Responses average ~240 tokens. Two caveats: the drip-rate and conceptual prompts often ran into the token
limit because the `<think>` block loops, and a single non-streaming `curl` measured ~6 tok/s against
~2.9 tok/s here (one sample, not confirmed, streaming overhead is a possible cause).

Resource usage (see section 2): idle 3m CPU and ~3.1 GiB; during the benchmark ~1.1 cores and ~3.3 GiB.

## 5. Technical analysis (max. 15 lines)

- `--dtype=float32`: CPU kernels for float16/bfloat16 are unreliable or slow, so float32 is the safe choice.
  Cost: 0.6B parameters x 4 bytes = ~2.4 GB of weights.
- `--max_model_len=2048`: prompts are short, so 2048 tokens cover the prompt plus a long reasoning block
  and keep the KV cache small; RAM stays flat under load.
- Memory: ~3.1 GiB idle and ~3.3 GiB peak (weights plus runtime) against an 8Gi limit. No OOMKilled; 4-5Gi
  would also have been enough.
- CPU: 4 cores requested, ~1.1 used. A single generation stream is mostly memory-bound and the Hugging Face
  backend does not parallelise it, so 2 cores would probably give the same speed (not tested).
- Concurrency does not help: 2.78 tok/s total with 2 requests vs 2.86 with 1. Requests are served one at a
  time, so the second waits and its TTFT grows from 1 s to ~74 s.
- Latency: ~84 s for ~240 tokens at ~3 tok/s. Fine for a demo or batch test, too slow for interactive use,
  and the `<think>` block multiplies the tokens to generate.
- Startup: loading the model takes minutes on CPU, hence the long startup probe and 1800 s progress deadline.
- Improvements: disable thinking (`enable_thinking: false`), quantise the model, lower the CPU request.

## 6. Troubleshooting log

- Qwen3 not supported by the default runtime of KServe v0.14.0-rc0: pinned the image
  `kserve/huggingfaceserver:v0.21.0` in the InferenceService.
- Segmentation fault while downloading the model (hf-xet): set `HF_HUB_DISABLE_XET=1`.
- Slow first start (model download and load on CPU): `progressDeadline` of 1800 s and startup/readiness
  probes on `/v1/models/qwen3-dgm-arca`.
- OpenAI routes live under `/openai/v1/...` in KServe, not `/v1/...`; the scripts try both.
- Benchmark and Monitoring were run on a separate GKE Autopilot cluster built from the course recipe, with
  the same manifest (CPU only, 1 replica).

## Security

The Hugging Face token and the GCP service account key are never committed. They live in GitHub Actions
secrets (`HF_TOKEN`, `GCP_SA_KEY`, `GKE_CLUSTER`, `GKE_REGION`) and `k8s/Secret.yaml` only holds placeholders.
