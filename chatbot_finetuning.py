from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import SFTTrainer
from huggingface_hub import login

login(token="")

model_id = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)

tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'

dataset = load_dataset("json", data_files="/kaggle/input/f1-api-finetuning-dataset/f1_llama_dataset_all_data.json", split="train")

def format(example):
    return {
        "prompt": example['instruction'].strip(),
        "completion": example['output'].strip()
    }

dataset = dataset.map(format, remove_columns=dataset.column_names)
print(dataset[0])

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
)

training_args = TrainingArguments(
    output_dir="/kaggle/working/f1-llama3-finetuned",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()

final_model_dir = "/kaggle/working/f1-llama3-local"
trainer.model.save_pretrained(final_model_dir)
tokenizer.save_pretrained(final_model_dir)

print(f"Model and tokenizer saved to {final_model_dir}")