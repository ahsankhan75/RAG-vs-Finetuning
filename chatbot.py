from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from huggingface_hub import login

login(token="")

model_path = "./f1-llama3-local"
base_model_id = "meta-llama/Llama-3.2-1B-Instruct"

model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_path)

LLM = pipeline("text-generation",model=model,tokenizer=tokenizer)
output = LLM("Hello",max_new_tokens=50, temperature=0.1)
print(output[0]['generated_text'])