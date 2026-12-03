# Despliegue de Qwen3-0.6B fine-tuneado (LoRA) en GKE con KServe, solo CPU
*Proyecto final de Ingeniería de Modelos, Máster en Inteligencia Artificial (ICAI), curso 2026-2027*

## Fase 1: Preparación del modelo en Hugging Face Hub

**Modelo publicado:** [tgarviagallego/qwen3-0.6b-dgm-arca-merged](https://huggingface.co/tgarviagallego/qwen3-0.6b-dgm-arca-merged)

Utilizamos el modelo de razonamiento que entrenamos para la asignatura de Modelos Generativos Profundos. Resuelve problemas de cálculo de dosis y diluciones propios de la práctica clínica, como calcular una velocidad de infusión o la concentración tras una dilución. Es un proyecto académico, no una herramienta para uso clínico.

Partimos de [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) como base y de un adaptador LoRA entrenado por nosotras ([raquelfes11/dgm-arca-sft-lora](https://huggingface.co/raquelfes11/dgm-arca-sft-lora)), obtenido mediante fine-tuning supervisado (SFT) con r=16, α=32 y dropout 0,05 sobre todas las capas lineales (atención y MLP). No utilizamos la versión entrenada con GRPO. El entrenamiento usó 1557 trazas de razonamiento verificadas, correspondientes a sistemas sintéticos de cálculo de dosis y diluciones, generadas por Qwen3-4B como profesor, en español y en el formato `<think>…</think>` seguido de `<answer>…</answer>`.

Como el runtime `kserve-huggingfaceserver` con `--backend=huggingface` necesita los pesos completos, el adaptador se fusionó con el modelo base mediante `merge_and_unload()` (script en `scripts/fusion_model_adapter.py`). Tras comprobarlo con una generación de prueba en local, se publicó en el repositorio enlazado arriba, que incluye los pesos fusionados en bfloat16 (`model.safetensors`, ~1,2 GB) y el tokenizador (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`).

# Authors

- **Names:** Raquel Fernández, Matteo Ferrari, Teresa X. Garvía and Isabel V. Morell

# License

This project is licensed under the MIT License. See the [MIT License](https://opensource.org/licenses/MIT).
