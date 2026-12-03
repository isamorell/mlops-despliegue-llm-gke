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
TODO: paste the output showing READY = True
```

### `kubectl top pod`

```text
TODO: paste the output (idle and during inference)
```

### Google Monitoring dashboard

TODO: screenshots of container CPU and memory, idle versus inference. The benchmark prints the UTC start
and end time of each phase, so the window can be located in the dashboard.

## 3. Inference evidence

Request (see `scripts/curl_test.sh`):

```bash
TODO: exact command used
```

Response:

```json
TODO: response showing the behaviour of the fine-tuned model
```

## 4. Benchmark

Command:

```bash
python3 scripts/benchmark.py --url <URL> --host <HOSTNAME> --model qwen3-dgm-arca --runs 5 --concurrency 2
```

The script sends five Spanish prompts from `scripts/prompts.json` (dose by weight, infusion rate, dilution,
drip rate and one conceptual question), several times each, with streaming enabled. It reports total
latency, time to first token (TTFT), generated tokens and tokens per second.

| Phase | Latency (s) | TTFT (s) | Tokens/s (decode) |
|---|---|---|---|
| Sequential | TODO | TODO | TODO |
| Concurrent (x2) | TODO | TODO | TODO |

Resource usage measured in Google Monitoring: TODO (idle CPU/RAM, peak CPU/RAM during the benchmark).

## 5. Technical analysis (max. 15 lines)

TODO. To cover: why `--dtype` was chosen, the value of `--max_model_len`, the CPU and RAM requests and
limits and how they relate to the model size, the probe timings, and a short reflection on the latency and
tokens per second observed on CPU.

## 6. Troubleshooting log

TODO: issues found during the deployment (Pending, OOMKilled, probes, dtype, chat template) and how each
one was fixed.

## Security

The Hugging Face token and the GCP service account key are never committed. They live in GitHub Actions
secrets (`HF_TOKEN`, `GCP_SA_KEY`, `GKE_CLUSTER`, `GKE_REGION`) and `k8s/Secret.yaml` only holds placeholders.
