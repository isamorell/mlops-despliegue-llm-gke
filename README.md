# Despliegue de Qwen3-0.6B fine-tuneado (LoRA) en GKE con KServe, solo CPU
*Proyecto final de Ingeniería de Modelos, Máster en Inteligencia Artificial (ICAI), curso 2026-2027*

# Fase 1: Preparación del modelo en Hugging Face Hub
Enlace al modelo de HuggingFace Hub: [tgarviagallego/qwen3-0.6b-dgm-arca-merged](https://huggingface.co/tgarviagallego/qwen3-0.6b-dgm-arca-merged)

Vamos a utilizar el modelo de razonamiento que entrenamos para la asignatura de Modelos Generativos. Es un modelo que resuelve problemas de cálculo de dosis y diluciones, como los que aparecen en la práctica clínica (por ejemplo, calcular una velocidad de infusión o la concentración tras una dilución).

Partimos de [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) como base y de un adaptador LoRA entrenado por nosotras ([raquelfes11/dgm-arca-sft-lora](https://huggingface.co/raquelfes11/dgm-arca-sft-lora)), obtenido mediante fine-tuning supervisado (SFT) con $r=16$, $\alpha=32$ y dropout 0,05 sobre todas las capas lineales (atención y MLP). No utilizamos la versión con GRPO. Entrenamos con 1557 trazas de razonamiento verificadas, correspondientes a sistemas sintéticos de cálculo de dosis y diluciones. Las trazas las generó Qwen3-4B como profesor, en el formato <think>...</think><answer>...</answer> y en español. Como el runtime `0kserve-huggingfaceserver` con `--backend=huggingface` necesita los pesos completos, el adaptador se fusionó con el modelo base mediante `merge_and_unload()` (en `scripts/fusion_model_adapter.py`). Lo comprobamos con una generación de prueba en local y lo publicamos en un repositorio propio, con los pesos en bfloat16 (el que está arriba del todo).

# Authors

- **Names:** Raquel Fernández, Matteo Ferrari, Teresa X. Garvía and Isabel V. Morell

# License

This project is licensed under the MIT License. See the [MIT License](https://opensource.org/licenses/MIT).
