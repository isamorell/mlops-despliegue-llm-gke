#!/usr/bin/env python3
"""Benchmark de un endpoint compatible con la API de OpenAI desplegado con KServe en CPU.

Lanza peticiones a chat/completions con los prompts de prompts.json y mide la latencia
total, el tiempo hasta el primer token (TTFT), los tokens generados y los tokens por
segundo. Usa solo la libreria estandar, asi que no hay nada que instalar.

Ejemplos de uso:

    # Con port-forward al servicio
    python3 scripts/benchmark.py --url http://localhost:8080 --model dgm-arca-sft

    # A traves del ingress de Istio (KServe enruta por cabecera Host)
    python3 scripts/benchmark.py --url http://<INGRESS_IP> --host <SERVICE_HOSTNAME> \
        --model dgm-arca-sft --runs 5 --concurrency 1

Cada fase imprime su hora de inicio y fin en UTC. Sirve para localizar esa ventana en el
dashboard de Google Monitoring y comparar el consumo en reposo con el de inferencia.
"""

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# KServe expone las rutas de OpenAI bajo /openai. Se prueba primero esa y despues la
# ruta plana por si la version del runtime la publica sin prefijo.
CANDIDATE_PATHS = ["/openai/v1/chat/completions", "/v1/chat/completions"]


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def build_request(url, host, body):
    headers = {"Content-Type": "application/json"}
    if host:
        headers["Host"] = host
    return urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)


def detect_path(base_url, host, model, timeout):
    """Devuelve la primera ruta de chat/completions que no responde 404."""
    probe = {
        "model": model,
        "messages": [{"role": "user", "content": "hola"}],
        "max_tokens": 1,
    }
    for path in CANDIDATE_PATHS:
        try:
            with urllib.request.urlopen(
                build_request(base_url + path, host, probe), timeout=timeout
            ):
                return path
        except urllib.error.HTTPError as err:
            if err.code != 404:
                # La ruta existe pero ha fallado por otra causa, se deja pasar
                return path
        except urllib.error.URLError as err:
            sys.exit(f"No se puede conectar con {base_url}: {err.reason}")
    sys.exit("Ninguna ruta de chat/completions responde. Revisa la URL y el nombre del modelo.")


def one_request(url, host, model, prompt, max_tokens, temperature, timeout, no_thinking=False):
    """Hace una peticion en streaming y devuelve sus metricas."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if no_thinking:
        # Qwen3 genera un bloque de razonamiento por defecto; esto lo desactiva en la plantilla
        body["chat_template_kwargs"] = {"enable_thinking": False}
    start = time.perf_counter()
    first_token = None
    chunks = 0
    usage_tokens = None
    text = []
    try:
        with urllib.request.urlopen(build_request(url, host, body), timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if event.get("usage"):
                    usage_tokens = event["usage"].get("completion_tokens")
                for choice in event.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if first_token is None:
                            first_token = time.perf_counter()
                        chunks += 1
                        text.append(piece)
    except (urllib.error.URLError, TimeoutError) as err:
        return {"ok": False, "error": str(err)}

    end = time.perf_counter()
    latency = end - start
    ttft = (first_token - start) if first_token else None
    # Si el servidor no devuelve usage se aproxima con el numero de chunks recibidos
    tokens = usage_tokens if usage_tokens is not None else chunks
    decode_time = (end - first_token) if first_token else None
    return {
        "ok": True,
        "latency_s": latency,
        "ttft_s": ttft,
        "completion_tokens": tokens,
        "tokens_from_usage": usage_tokens is not None,
        "tokens_per_s_overall": tokens / latency if latency > 0 else None,
        "tokens_per_s_decode": (tokens - 1) / decode_time
        if decode_time and decode_time > 0 and tokens > 1
        else None,
        "text": "".join(text),
    }


def summarize(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "p50": statistics.median(values),
        "p95": ordered[p95_index],
        "min": ordered[0],
        "max": ordered[-1],
    }


def run_phase(name, jobs, concurrency, args, url):
    """Ejecuta una lista de (prompt_id, prompt) y devuelve los resultados."""
    print(f"\n=== Fase: {name} (concurrencia {concurrency}) ===")
    print(f"Inicio: {now_utc()}")
    results = []

    def work(job):
        pid, prompt = job
        res = one_request(
            url, args.host, args.model, prompt, args.max_tokens, args.temperature, args.timeout,
            args.no_thinking,
        )
        res["prompt_id"] = pid
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        for res in pool.map(work, jobs):
            results.append(res)
            if res["ok"]:
                print(
                    f"  {res['prompt_id']:<16} {res['latency_s']:6.1f} s  "
                    f"ttft {res['ttft_s'] if res['ttft_s'] is None else round(res['ttft_s'], 2)} s  "
                    f"{res['completion_tokens']:4d} tok  "
                    f"{res['tokens_per_s_overall'] or 0:5.2f} tok/s"
                )
            else:
                print(f"  {res['prompt_id']:<16} ERROR: {res['error']}")
    print(f"Fin:    {now_utc()}")
    return results


def print_summary(name, results):
    ok = [r for r in results if r["ok"]]
    print(f"\n--- Resumen {name}: {len(ok)}/{len(results)} peticiones correctas ---")
    for label, key in [
        ("Latencia total (s)", "latency_s"),
        ("TTFT (s)", "ttft_s"),
        ("Tokens generados", "completion_tokens"),
        ("Tokens/s (total)", "tokens_per_s_overall"),
        ("Tokens/s (decodificacion)", "tokens_per_s_decode"),
    ]:
        s = summarize([r[key] for r in ok])
        if s["n"] == 0:
            print(f"  {label:<28} sin datos")
        else:
            print(
                f"  {label:<28} media {s['mean']:.2f}  std {s['std']:.2f}  "
                f"p50 {s['p50']:.2f}  p95 {s['p95']:.2f}  "
                f"min {s['min']:.2f}  max {s['max']:.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--url", required=True, help="URL base, por ejemplo http://localhost:8080")
    parser.add_argument("--host", default=None, help="Cabecera Host (hostname del InferenceService si se pasa por Istio)")
    parser.add_argument("--model", default="qwen3-dgm-arca", help="Valor de --model_name del InferenceService")
    parser.add_argument("--path", default=None, help="Ruta de la API; si no se da se autodetecta")
    parser.add_argument("--prompts", default=str(Path(__file__).with_name("prompts.json")))
    parser.add_argument("--runs", type=int, default=3, help="Repeticiones de cada prompt en cada fase")
    parser.add_argument("--concurrency", type=int, default=1, help="Peticiones simultaneas en la fase de carga")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--no-thinking", action="store_true",
                        help="Desactiva el bloque de razonamiento de Qwen3 (enable_thinking=false)")
    parser.add_argument("--timeout", type=float, default=600, help="Timeout por peticion en segundos")
    parser.add_argument("--warmup", type=int, default=1, help="Peticiones de calentamiento que no cuentan")
    parser.add_argument("--output", default="benchmark_results.json", help="Fichero JSON de salida")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))

    path = args.path or detect_path(base_url, args.host, args.model, args.timeout)
    url = base_url + path
    print(f"Endpoint: {url}")
    print(f"Modelo: {args.model}, max_tokens: {args.max_tokens}, temperature: {args.temperature}")

    # Calentamiento: la primera peticion suele ser mas lenta por cargas perezosas
    if args.warmup:
        print(f"\nCalentamiento ({args.warmup} peticion/es)...")
        for _ in range(args.warmup):
            one_request(url, args.host, args.model, prompts[0]["prompt"],
                        args.max_tokens, args.temperature, args.timeout, args.no_thinking)

    jobs = [(p["id"], p["prompt"]) for _ in range(args.runs) for p in prompts]

    phases = {}
    phases["secuencial"] = run_phase("secuencial", jobs, 1, args, url)
    print_summary("secuencial", phases["secuencial"])

    if args.concurrency > 1:
        name = f"concurrente x{args.concurrency}"
        phases[name] = run_phase(name, jobs, args.concurrency, args, url)
        print_summary(name, phases[name])

    # Se guardan todas las respuestas para poder citar evidencias en el README
    Path(args.output).write_text(
        json.dumps(
            {
                "endpoint": url,
                "model": args.model,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "phases": phases,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nResultados completos guardados en {args.output}")


if __name__ == "__main__":
    main()
