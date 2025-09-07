from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import torch

# -------------------------------
# 1️⃣ Select Open Model
# -------------------------------
model_name = "mistralai/Mistral-7B-Instruct"  # Open model, no login required
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16)

# -------------------------------
# 2️⃣ Load Dataset
# -------------------------------
dataset = load_dataset("json", data_files="data/book_dataset.jsonl")["train"]

# -------------------------------
# 3️⃣ Configure LoRA
# -------------------------------
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # May need adjustment depending on model
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, peft_config)

# -------------------------------
# 4️⃣ Tokenize Dataset
# -------------------------------
def tokenize_fn(example):
    prompt = (
        f"### Instruction:\n{example['instruction']}\n"
        f"### Input:\n{example['input']}\n"
        f"### Response:\n{example['output']}"
    )
    return tokenizer(prompt, truncation=True, max_length=1024)

tokenized = dataset.map(tokenize_fn, batched=False)

# -------------------------------
# 5️⃣ Training Arguments
# -------------------------------
training_args = TrainingArguments(
    output_dir="models/lora",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=1,
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
    fp16=True
)

# -------------------------------
# 6️⃣ Trainer & Training
# -------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    tokenizer=tokenizer
)

trainer.train()
model.save_pretrained("models/lora")
print("✅ LoRA fine-tuned model saved locally in models/lora")
