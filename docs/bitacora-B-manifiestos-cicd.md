# Bitácora — Persona B: Manifiestos y CI/CD

Registro de lo que se hace en la parte B (manifiestos de Kubernetes y workflow de GitHub Actions), pensado como material para la memoria final. Cada entrada: fecha, qué se hizo, por qué y resultado.

---

## 2026-12-03 — Punto de partida

**Estado del repo** (`isamorell/mlops-despliegue-llm-gke`, commit `52f7e06 first commit`):

| Fichero | Contenido |
|---|---|
| `.github/workflows/deploy.yml` | En cada push a `main`: autentica en GCP con `GCP_SA_KEY`, obtiene credenciales del clúster (`GKE_CLUSTER`, `GKE_REGION`), crea el namespace `kserve-test`, crea el Secret `hf-secret` a partir de `secrets.HF_TOKEN` y aplica `k8s/InferenceService.yaml`. |
| `k8s/InferenceService.yaml` | Plantilla CPU de la práctica anterior: `google/gemma-1.1-2b-it`, `--backend=huggingface`, `--dtype=bfloat16`, 4 CPU / 16Gi, sin probes, sin `--max_model_len`. |
| `k8s/InferenceServiceVLLM.yaml` | Variante GPU (nvidia-l4, `nvidia.com/gpu: 1`). No aplica al proyecto (CPU-only). |
| `README.md` | Solo autores y licencia. |

**Bloqueado por:** A (modelo fusionado Qwen3-0.6B subido a Hugging Face). Hace falta el `model_id` final y saber si el repo es público o privado.

## Cambios previstos

1. **`--model_id` / `--model_name`**: apuntar al repo HF de A. Renombrar el InferenceService (ahora `huggingface-gemma2`).
2. **`--dtype=float32`**: float16 falla en CPU (`addmm_impl_cpu_ not implemented for 'Half'`). bfloat16 depende de la CPU del nodo; float32 es lo seguro y con 0.6B parámetros cabe sin problema (~2.4 GB de pesos).
3. **`--max_model_len`**: añadirlo (1024–2048) para acotar la caché KV.
4. **Recursos**: los 16Gi de la plantilla eran para un modelo de 2B. Para 0.6B en float32 deberían bastar ~6–8Gi; ajustar tras ver el consumo real con `kubectl top pod` (lo mide C).
5. **Probes**: añadir `startupProbe` y `readinessProbe` con margen amplio para la descarga y carga del modelo. Comprobar si KServe está en modo Serverless (Knative) o RawDeployment, porque Knative limita qué probes se aceptan.
6. **GPU**: eliminar `k8s/InferenceServiceVLLM.yaml` (o moverlo fuera de `k8s/`) para que no quede ninguna referencia a `nvidia.com/gpu`.
7. **`k8s/Secret.yaml`**: crearlo con un placeholder (lo pide el enunciado). El workflow sigue creando el Secret real desde `secrets.HF_TOKEN`, así el token nunca está en el repo.
8. **Secretos de GitHub**: `GCP_SA_KEY`, `GKE_CLUSTER`, `GKE_REGION`, `HF_TOKEN`.
9. **Workflow**: añadir un paso que espere a `READY=True` (`kubectl wait`) y muestre `kubectl get isvc`, para que el resultado se vea en el log de Actions.

---

## 2026-12-03 — Pull de la fase 1 (A) y adaptación de manifiestos

**Lo que entrega A** (commit `a527cc6 fase 1`): `scripts/fusion_model_adapter.py` fusiona el adaptador LoRA `raquelfes11/dgm-arca-sft-lora` con `Qwen/Qwen3-0.6B` (`merge_and_unload()`) y lo sube a **`tgarviagallego/qwen3-0.6b-dgm-arca-merged`**.

**Comprobación del repo en Hugging Face** (API pública):
- Repo público y no gated: el token no es imprescindible, pero se mantiene el Secret como acceso seguro (lo pide el enunciado y sirve si el repo pasa a privado).
- Ficheros: `config.json`, `model.safetensors` (1.19 GB, guardado en bfloat16), `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`. Como hay plantilla de chat, se puede usar `/v1/chat/completions`.
- Arquitectura (`config.json`): `Qwen3ForCausalLM`, 28 capas, hidden 1024, 16 cabezas de atención / 8 KV, head_dim 128, contexto máximo 40960, `tie_word_embeddings: true`.

**Repo de referencia:** KServe en modo **Serverless** (Knative + Istio) sobre **GKE Autopilot**. Esto afecta a los timeouts de arranque y a las probes.

### Cambios en `k8s/InferenceService.yaml`

| Parámetro | Antes (plantilla) | Ahora | Motivo |
|---|---|---|---|
| `metadata.name` / `--model_name` | `huggingface-gemma2` / `gemma2` | `qwen3-dgm-arca` | Nuestro modelo |
| `--model_id` | `google/gemma-1.1-2b-it` | `tgarviagallego/qwen3-0.6b-dgm-arca-merged` | Modelo fusionado de A |
| `--dtype` | `bfloat16` | `float32` | `float16` falla en CPU (`addmm_impl_cpu_`) y `bfloat16` depende del juego de instrucciones del nodo, que en Autopilot no controlamos. Con 0.6B parámetros, el coste de memoria de float32 es asumible. |
| `--max_model_len` | — | `2048` | Acota la caché KV. Cálculo: 28 capas × 2 (K,V) × 8 cabezas × 128 × 4 B ≈ 224 KiB/token → unos 0.45 GiB con 2048 tokens. |
| CPU | 4 / 4 | 4 / 4 | Se mantiene. La generación en CPU escala con los núcleos. |
| Memoria | 16Gi / 16Gi | 8Gi / 8Gi | Pesos fp32 ≈ 0.6B × 4 B ≈ 2.4 GB, más KV ≈ 0.45 GB, más runtime (Python, PyTorch, servidor) ≈ 2–3 GB → unos 5–6 GB. 8Gi deja margen. Se revisará con `kubectl top pod`. |
| `minReplicas`/`maxReplicas` | — | 1 / 1 | Sin scale-to-zero: cada arranque en frío en CPU tarda minutos. |
| Anotación `serving.knative.dev/progress-deadline` | — | `1800s` | Knative da la revisión por fallida si no está lista en 600 s (valor por defecto). Descargar y cargar en CPU puede tardar más. |
| `startupProbe` | — | GET `/v1/models/qwen3-dgm-arca`:8080, cada 10 s, 90 fallos (15 min) | Evita reinicios prematuros (`CrashLoopBackOff`) mientras el modelo carga. |
| `readinessProbe` | — | Mismo endpoint, cada 10 s, 3 fallos | Solo enruta tráfico si el modelo está cargado (KServe responde 503 si no lo está). |

### Otros cambios
- **`k8s/InferenceServiceVLLM.yaml` eliminado**: pedía `nvidia.com/gpu` y un nodo L4, y el proyecto es CPU-only.
- **`k8s/Secret.yaml` nuevo**: Secret `hf-secret` con el placeholder `<HF_TOKEN_PLACEHOLDER>`. No se aplica desde el workflow; es la plantilla para un despliegue manual.
- **`.github/workflows/deploy.yml`**:
  - El Secret se crea con `kubectl create secret --from-literal` leyendo `HF_TOKEN` de una variable de entorno. Antes se interpolaba el token dentro del texto del script mediante un heredoc.
  - Se separa en pasos: credenciales → namespace + secret → apply → espera.
  - Paso `kubectl wait --for=condition=Ready ... --timeout=30m` seguido de `kubectl get isvc`, para que la evidencia de `READY=True` quede en el log de Actions.
  - Paso de diagnóstico que solo se ejecuta si algo falla: `describe` del isvc y de los pods, logs del `kserve-container` y eventos. Sirve de apoyo a C.
  - Se añade `workflow_dispatch` para relanzarlo a mano. El push solo dispara el despliegue si cambia `k8s/` o el workflow, así los commits de README o scripts no redespliegan.
  - `actions/checkout@v3` → `@v4`.

### Riesgos abiertos (a verificar en el primer despliegue)
1. **Compatibilidad transformers v5 → v4.** A guardó el modelo con `transformers 5.25.1`. El `config.json` usa `rope_parameters` en vez de `rope_theta` y `dtype` en vez de `torch_dtype`, y `tokenizer_config.json` tiene `extra_special_tokens` como lista. Si la imagen de `kserve-huggingfaceserver` del clúster trae transformers 4.x:
   - el tokenizador puede fallar al cargar (`'list' object has no attribute 'keys'`);
   - peor aún, `rope_theta` volvería al valor por defecto (10000 en lugar de 1000000) sin dar ningún error, y el modelo respondería mal.
   - Comprobar con `kubectl get clusterservingruntime kserve-huggingfaceserver -o jsonpath='{.spec.containers[0].image}'`. Si es v4, A debería añadir `"rope_theta": 1000000` y `"torch_dtype": "bfloat16"` al `config.json` y pasar `extra_special_tokens` a `additional_special_tokens`. Con eso el modelo carga en ambas versiones.
2. **`--max_model_len` con `--backend=huggingface`.** Es un argumento del motor vLLM. Con el backend de transformers el límite equivalente es `--max_length`. Hay que comprobar en los logs que el argumento se acepta y no tumba el arranque.
3. **Probes en Knative.** Knative solo permite probes en el puerto del contenedor (8080). Si el webhook rechaza la `startupProbe`, se quita y se confía en `progress-deadline` + `readinessProbe`.
4. **Thinking de Qwen3.** La plantilla de chat activa `<think>` por defecto. Para las pruebas de D: `"chat_template_kwargs": {"enable_thinking": false}` en la petición.

### Secretos de GitHub necesarios (Settings → Secrets and variables → Actions)
`GCP_SA_KEY` (JSON de la service account), `GKE_CLUSTER`, `GKE_REGION`, `HF_TOKEN` (token de lectura de HF).

## 2026-12-03 — Token de Hugging Face: opcional pero mantenido

**Decisión:** se mantiene el mecanismo del token (secreto de GitHub `HF_TOKEN` → Secret `hf-secret` → variable `HF_TOKEN` del pod), pero la referencia en el `InferenceService` pasa a `optional: true`.

**Por qué se mantiene aunque el modelo sea público:**
- El enunciado pide configurar acceso seguro al modelo y entregar `Secret.yaml` con un placeholder.
- Si el repo del modelo pasa a privado, el despliegue sigue funcionando sin cambios.
- Las descargas autenticadas tienen límites de uso más altos que las anónimas.

**Por qué `optional: true`:** como el repo es público, el pod debe poder arrancar aunque falte el token. Si `HF_TOKEN` no existe en GitHub, el workflow crea el Secret con valor vacío y `huggingface_hub` descarga de forma anónima.

**Modelo de seguridad del token:**
- Nunca va en ficheros del repo: `Secret.yaml` solo lleva el placeholder. Un token commiteado lo puede usar cualquiera, y además Hugging Face revoca automáticamente los tokens que detecta publicados en GitHub.
- Como secreto de GitHub Actions se guarda cifrado, no se puede ver en la interfaz y en los logs aparece como `***`. Solo lo usa el workflow, y en el clúster solo el pod para descargar el modelo.
- Quien tenga permisos de escritura en el repo podría modificar el workflow para sacarlo. Por eso se usa un **token fine-grained de solo lectura**, limitado al repo del modelo (mínimo privilegio).

<!-- Siguientes entradas: añadir debajo con fecha -->
