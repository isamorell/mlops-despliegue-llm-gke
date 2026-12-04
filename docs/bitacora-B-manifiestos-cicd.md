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

## 2026-12-03 — Primera ejecución del workflow (commit `fdf7b2d`)

**Resultado:** ❌ fallo en el paso *Authenticate with Google Cloud* (run `47061871712`). Los pasos siguientes no llegaron a ejecutarse.

**Error** (anotación del job):
> google-github-actions/auth failed with: the GitHub Action workflow must specify exactly one of "workload_identity_provider" or "credentials_json"! If you are specifying input values via GitHub secrets, ensure the secret is being injected into the environment.

**Diagnóstico:** `credentials_json: ${{ secrets.GCP_SA_KEY }}` llega vacío, es decir, el secreto `GCP_SA_KEY` no está dado de alta en el repo. Las ejecuciones de `first commit` y `fase 1` fallaron exactamente igual, así que el problema no viene de los cambios de la fase 2: es configuración del repo.

**Solución:** dar de alta en *Settings → Secrets and variables → Actions* los secretos `GCP_SA_KEY` (el JSON completo de la service account), `GKE_CLUSTER` y `GKE_REGION`, y relanzar con *Run workflow* (`workflow_dispatch`).

**Aviso menor:** GitHub avisa de que `actions/checkout@v4` usa Node.js 20, que está obsoleto. No bloquea nada.

## 2026-12-03 — Segundo intento tras dar de alta los secretos

- **Run `47062633597`** (push del commit `a845cd8` de Isabel) y **re-run de `47061871712`** (08:00–08:01 UTC): ❌ el mismo error en *Authenticate with Google Cloud*. `secrets.GCP_SA_KEY` sigue llegando vacío al workflow.
- **El commit `a845cd8` cambia el workflow:** nuevo nombre ("Deploy InferenceService to GKE"), una variable `PROJECT_ID` leída de `secrets.GCP_PROJECT_ID` (todavía no la usa ningún paso) y `actions/checkout` de `@v4` a `@v3`. Ninguno de los cambios afecta al error.
- **Causas posibles a comprobar:**
  1. Los runs se lanzaron antes de guardar el secreto. Solución: relanzar.
  2. El nombre no coincide exactamente con `GCP_SA_KEY` (mayúsculas, espacios u otro nombre).
  3. Se guardó en *Environments* o en la pestaña *Variables* en lugar de *Repository secrets*.

## 2026-12-03 — Tercer intento (run `47063625314`, `workflow_dispatch` sobre `a845cd8`)

- ✅ Ya pasan *Authenticate with Google Cloud*, *setup-gcloud*, *Get GKE credentials* y *Create namespace and HF secret*: los secretos llegan bien al workflow.
- ❌ Falla *Deploy InferenceService* (`kubectl apply -f k8s/InferenceService.yaml`, exit code 1). Como el job falló antes de la espera, *Wait for READY=True* no llegó a ejecutarse.
- **Causa** (log del paso):
  > error: resource mapping not found for name: "qwen3-dgm-arca" namespace: "kserve-test" from "k8s/InferenceService.yaml": no matches for kind "InferenceService" in version "serving.kserve.io/v1beta1" — ensure CRDs are installed first

  En *Diagnostics on failure* sale además: `the server doesn't have a resource type "isvc"`.
- **Diagnóstico:** el clúster al que apuntan `GKE_CLUSTER`/`GKE_REGION` es accesible (se crean el namespace y el Secret), pero **no tiene KServe instalado**: no existe el CRD `InferenceService`. Es un problema de infraestructura, no del manifiesto. El manifiesto ni siquiera llega a validarse.
- **Opciones:**
  1. Si el secreto apunta a un clúster equivocado, cambiarlo por el de la práctica, que sí tenía KServe (si no se desmontó al terminarla).
  2. Instalar KServe en este clúster. Hay dos modos:
     - **Serverless:** cert-manager + Istio + Knative + KServe, igual que el repo de referencia.
     - **RawDeployment:** solo cert-manager + KServe; KServe crea Deployments y Services normales de Kubernetes. Es más ligero y no tiene las limitaciones de Knative sobre probes y timeouts.

## 2026-12-03 — Cuarto intento: KServe instalado, el pod entra en `CrashLoopBackOff`

Tras instalar KServe en el clúster se relanzó la run `47063625314` (intento 2). `kubectl apply` ya funciona, pero *Wait for READY=True* se queda esperando.

**Estado** (`kubectl get isvc,pods` / `describe` / `logs`, a los 19 min):
- `isvc qwen3-dgm-arca`: `READY=False`. El pod está `0/2 CrashLoopBackOff` con 7 reinicios.
- Eventos, en orden:
  1. `FailedScheduling` (Insufficient cpu/memory): Autopilot no tenía un nodo libre y creó uno (`nap-...`).
  2. Descarga de la imagen `kserve/huggingfaceserver` (~5 GB).
  3. El contenedor arranca y muere una y otra vez.
  4. `Startup probe failed ... connection refused`, porque el servidor muere antes de abrir el puerto 8080.
- Hay un `queue-proxy` en el pod, lo que confirma que KServe está en modo Serverless (Knative). Knative aceptó la `startupProbe`.

**Error en los logs del `kserve-container`:**
> ValueError: The checkpoint you are trying to load has model type `qwen3` but Transformers does not recognize this architecture. [...] KeyError: 'qwen3'

(El aviso `libcuda.so.1` de vLLM es inofensivo: en un nodo sin GPU vLLM no se carga y se usa el backend huggingface.)

**Causa raíz:** el digest de la imagen del runtime (`sha256:8131567a…`) corresponde, según Docker Hub, a **`kserve/huggingfaceserver:v0.14.0-rc0`**. Esa versión lleva transformers < 4.51.0, y Qwen3 solo se reconoce a partir de la 4.51.0. Es el riesgo de compatibilidad de versiones previsto en la fase 2, pero más grave de lo esperado: no es que el config sea de transformers v5, es que la versión instalada ni siquiera conoce la arquitectura.

**Solución:** fijar en el `InferenceService` la imagen `index.docker.io/kserve/huggingfaceserver:v0.21.0` (campo `image` del contenedor del predictor, que sustituye a la imagen del runtime). Se eligió la v0.21.0 porque:
- es la última versión estable (la v0.22.0 sigue en rc);
- su `pyproject.toml` exige `transformers>=5.5.3`, así que lee el `config.json` guardado con transformers 5.25.1 (`rope_parameters`, `extra_special_tokens` como lista) sin necesidad de parchearlo;
- su `__main__.py` acepta `--max_model_len` también con `--backend=huggingface` (`--max_length` es un alias obsoleto), lo que cierra el riesgo 2;
- admite `--dtype=float32`.

Alternativa descartada: actualizar el `ClusterServingRuntime` de todo el clúster. Afectaría a otros despliegues y es trabajo de infraestructura; fijar la imagen en nuestro manifiesto deja el cambio versionado en el repo y acotado a nuestro servicio.

## 2026-12-03 — Quinto intento: imagen v0.21.0, segfault al descargar el modelo

**Avance:** con la imagen nueva (digest `sha256:239cde26…`) desaparece el `KeyError: 'qwen3'`. Los logs llegan a `Loading generative model ... in torch.float32` y `Decoder-only model detected`.

**Nuevo fallo:** el contenedor termina con `Segfault` (`Reason: Error`, no `OOMKilled`, así que no es falta de memoria) justo al empezar a descargar el modelo de Hugging Face. La traza pasa por `xet_client` → `reqwest` → `rustls` → `aws_lc ... jent_entropy_init`. Es el cliente **hf-xet**, el descargador en Rust que `huggingface_hub` usa por defecto en las versiones recientes: falla al inicializar la fuente de entropía de su librería TLS (aws-lc) en este entorno de nodo.

**Solución aplicada:** variable de entorno `HF_HUB_DISABLE_XET=1` en el contenedor, para que `huggingface_hub` use la descarga HTTP clásica y no pase por ese código.

**Plan B si persiste:**
- que KServe descargue el modelo con su `storage-initializer` (`storageUri: hf://tgarviagallego/qwen3-0.6b-dgm-arca-merged`) y el servidor lo cargue desde disco;
- o probar otro tag de imagen.

## 2026-12-03 — Despliegue final: `READY=True` ✅

**Ejecución:** push del commit `f267e34` (`HF_HUB_DISABLE_XET=1`), después de que una compañera borrara el `isvc` anterior (`kubectl delete isvc qwen3-dgm-arca -n kserve-test`) para partir sin las revisiones que fallaban. El workflow terminó con éxito en todos los pasos, *Wait for READY=True* incluido (captura en `images/workflow-successful.png`).

**Resultado:**
```text
NAME             URL                                                        READY   ...   LATESTREADYREVISION
qwen3-dgm-arca   http://qwen3-dgm-arca.kserve-test.35.239.43.242.sslip.io   True    ...   qwen3-dgm-arca-predictor-00001
```
- El modelo se descarga por HTTP clásico, sin segfault, se carga en float32 y pasa la `startupProbe` y la `readinessProbe`.
- La configuración de la fase 2 se mantuvo sin cambios: `--dtype=float32`, `--max_model_len=2048`, 4 CPU / 8Gi, 1 réplica, progress-deadline de 1800 s, probes. Con ella funcionó; los dos únicos ajustes necesarios fueron la imagen y la variable xet.

**Validación de los parámetros elegidos** (mediciones de la fase 4, persona D):

| Parámetro | Previsión (fase 2) | Medido | Conclusión |
|---|---|---|---|
| Memoria | ~5–6 GB, limit 8Gi | 3195Mi en reposo, pico 3329Mi | Sin `OOMKilled`. 8Gi era conservador: 4–5Gi habrían bastado. |
| CPU | 4 núcleos | ~1.1 núcleos en inferencia (máx. 1213m), 3m en reposo | Sobredimensionado: el backend HF no paraleliza una sola generación. |
| `--max_model_len=2048` | Acotar la caché KV | Memoria plana bajo carga | Cumple su función. |
| `--dtype=float32` | Evitar errores de float16 en CPU | Sin errores de `Half` | Correcto. |
| Probes / progress-deadline | Arranque de varios minutos | Ningún reinicio prematuro una vez resuelto el código | Correcto. |

Rendimiento: unos 2.9 tokens/s y unos 84 s de latencia media por respuesta (secuencial). Con 2 peticiones concurrentes se atienden de una en una (TTFT ~74 s).

### Resumen del recorrido de la parte B

| # | Run / commit | Fallo | Causa | Arreglo |
|---|---|---|---|---|
| 1–2 | `fdf7b2d`, `a845cd8` | *Authenticate with Google Cloud* | Secretos de GitHub sin configurar | Dar de alta los secretos en el repo |
| 3 | `47063625314` (intento 1) | `kubectl apply`: no existe el kind `InferenceService` | KServe no estaba instalado en el clúster | Instalar KServe (infraestructura) |
| 4 | `47063625314` (intento 2) | `CrashLoopBackOff`, `KeyError: 'qwen3'` | Imagen del runtime v0.14.0-rc0 con transformers < 4.51 | `image: kserve/huggingfaceserver:v0.21.0` (`5dcfa74`) |
| 5 | `5dcfa74` | Segfault en `xet_client`/`aws_lc` | El descargador hf-xet falla en el nodo | `HF_HUB_DISABLE_XET=1` (`f267e34`) |
| ✅ | `f267e34` | — | — | `READY=True` |

**Lecciones para la memoria:**
- El paso de espera (`kubectl wait`) y el de diagnóstico en el workflow fueron clave. Sin ellos, el workflow habría salido "en verde" nada más hacer el `apply`, con el pod caído.
- Las versiones son tan importantes como los recursos: el modelo se guardó con transformers 5.x y el runtime por defecto del clúster era de finales de 2024. Fijar la imagen en el manifiesto deja la versión explícita y versionada.
- Distinguir `Reason: Error` de `OOMKilled` en `describe pod` evitó subir memoria sin motivo.
- Mejoras posibles: bajar a 2 CPU / 4–5Gi, desactivar el thinking (`enable_thinking: false`) y cuantizar el modelo.

<!-- Siguientes entradas: añadir debajo con fecha -->
