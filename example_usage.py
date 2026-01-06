import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from tfidf_trainer import TfidfLossTrainer


# Load tokenizer & dataset
tokenizer = AutoTokenizer.from_pretrained("gpt2")

tokenizer.pad_token = tokenizer.eos_token 

dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:1%]")

def tokenize(example):
    # 1. Tokenize the text
    outputs = tokenizer(
        example["text"], 
        truncation=True, 
        padding="max_length", 
        max_length=128
    )
    
    # 2. Create labels for Causal LM
    outputs["labels"] = [
        [(token if token != tokenizer.pad_token_id else -100) for token in seq]
        for seq in outputs["input_ids"]
    ]
    return outputs

# Map the dataset
dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
dataset.set_format("torch")

# Model
model = AutoModelForCausalLM.from_pretrained("gpt2")

# Training args
args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    logging_steps=10,
    report_to="none"
)

# Trainer with TF-IDF loss (K=16 is default)
trainer = TfidfLossTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    tokenizer=tokenizer
)

trainer.train()