import os
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

load_dotenv()                      # lee HF_TOKEN del .env
HF_TOKEN = os.environ["HF_TOKEN"]

BASE = "Qwen/Qwen3-0.6B"
ADAPTER = "raquelfes11/dgm-arca-sft-lora"
REPO = "tgarviagallego/qwen3-0.6b-dgm-arca-merged"

# 1. Cargar base + adaptador y fusionar
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()

# 2. Prueba rápida
msgs = [{"role": "user", "content": "Hola, ¿qué sabes hacer?"}]
inputs = tok.apply_chat_template(
    msgs,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
    enable_thinking=False,         # evita el bloque <think> en la prueba
)
out = model.generate(**inputs, max_new_tokens=100)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

# 3. Guardar en local (por si falla la subida)
model.save_pretrained("export", safe_serialization=True)
tok.save_pretrained("export")

# 4. Subir a Hugging Face
model.push_to_hub(REPO, token=HF_TOKEN)
tok.push_to_hub(REPO, token=HF_TOKEN)
print(f"Subido: https://huggingface.co/{REPO}")