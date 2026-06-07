from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from huggingface_hub import login

login(token="")

model_id = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

llm = pipeline(
    'text-generation',
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100,
    temperature=0.1,
    pad_token_id=tokenizer.eos_token_id 
)

prompt = "Who had the fastest lap in the 2010 Bahrain Grand Prix?"
print(llm(prompt)[0]["generated_text"])
