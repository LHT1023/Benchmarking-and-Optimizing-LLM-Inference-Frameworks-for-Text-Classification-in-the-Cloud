import time
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/home/hl3945/mistral-7b"

app = FastAPI()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model.eval()

class Request(BaseModel):
    text: str

@app.post("/classify")
def classify(req: Request):
    prompt = f"""[INST] Classify the following news into exactly one of these categories: World, Sports, Business, Sci/Tech.
Reply with only the category name, nothing else.

Text: {req.text} [/INST]"""

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    latency = time.time() - t0

    result = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return {"label": result, "latency_s": round(latency, 4)}

@app.get("/health")
def health():
    return {"status": "ok"}
