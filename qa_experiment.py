"""
Training script for TF-IDF weighted loss mitigation of verbatim memorization.
Replicates the 10x injection environment and saves checkpoints at 10%, 25%, 50%, 75%, and 100%.
"""

import os
import math
import random
import argparse
import torch
from tqdm import tqdm
from datasets import load_dataset
from collections import defaultdict, Counter
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    set_seed
)
from peft import get_peft_model, LoraConfig, TaskType

# ========================================
# Custom Components
# ========================================

class SaveAtPercentageCallback(TrainerCallback):
    """Saves LoRA adapters at specific percentages of training completion."""
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.percentages = [0.10, 0.25, 0.50, 0.75, 1.0]
        self.saved_percentages = set()

    def on_step_end(self, args, state, control, **kwargs):
        if state.max_steps <= 0: return
        progress = state.global_step / state.max_steps

        for p in self.percentages:
            if progress >= p and p not in self.saved_percentages:
                percent_label = int(p * 100)
                save_path = os.path.join(self.output_dir, f"checkpoint_{percent_label}")
                print(f"\n Saving {percent_label}% checkpoint to {save_path}")
                
                kwargs['model'].save_pretrained(save_path)
                kwargs['tokenizer'].save_pretrained(save_path)
                self.saved_percentages.add(p)

class TfidfTrainer(Trainer):
    """Token-level TF-IDF loss weighting overriding Standard Trainer."""
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        # Shift logic for Causal LM
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        token_losses = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1)
        ).view(shift_labels.size())

        # Batch-level Weight Calculation
        tfs = torch.zeros_like(token_losses)
        for i in range(shift_labels.size(0)):
            counts = Counter(shift_labels[i].tolist())
            tfs[i] = torch.tensor(
                [counts[t.item()] for t in shift_labels[i]], 
                dtype=torch.float, device=logits.device
            )

        dfs = defaultdict(int)
        for seq in shift_labels:
            unique_tokens = set(seq.tolist())
            for t in unique_tokens: dfs[t] += 1
        
        batch_N = shift_labels.size(0)
        weights = torch.zeros_like(token_losses)
        for i in range(shift_labels.size(0)):
            for j in range(shift_labels.size(1)):
                token_id = shift_labels[i, j].item()
                # IDF with smoothing
                idf = math.log((1 + batch_N) / (1 + dfs[token_id])) + 1.0
                weights[i, j] = tfs[i, j] * idf

        # Apply weights and normalize
        weighted_loss = (token_losses * weights).sum() / (weights.sum() + 1e-8)
        return (weighted_loss, outputs) if return_outputs else weighted_loss

class BlockDataset(torch.utils.data.Dataset):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return {k: torch.tensor(v) for k, v in self.data[idx].items()}

# ========================================
# Data Preparation Logic
# ========================================

def prepare_data(tokenizer, block_size, num_base=5000, num_inj=100, repetitions=10):
    print("Loading the Pile and WikiText...")
    pile = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True)
    wiki = load_dataset("wikitext", "wikitext-2-v1", split="train")
    
    corpus_tokens = []
    for i, ex in enumerate(pile):
        corpus_tokens.extend(tokenizer.encode(ex["text"], add_special_tokens=False))
        if i >= num_base: break
            
    print(f"Injecting targets with {repetitions}x repetition...")
    for i in range(num_inj):
        text = wiki[i]["text"]
        if len(text.split()) < 50: continue 
        inj_tokens = tokenizer.encode(text, add_special_tokens=False)
        
        for _ in range(repetitions):
            pos = random.randint(0, len(corpus_tokens))
            corpus_tokens[pos:pos] = inj_tokens
            
    # Chunk into fixed blocks
    blocks = [{"input_ids": corpus_tokens[i:i+block_size], "labels": corpus_tokens[i:i+block_size]} 
              for i in range(0, len(corpus_tokens)-block_size, block_size)]
    return BlockDataset(blocks)

# ========================================
# Main Execution
# ========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--output_dir", type=str, default="./results_tfidf")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Prepare Dataset
    train_dataset = prepare_data(tokenizer, block_size=256)

    # Setup Quantized Model & LoRA
    print("Initializing 4-bit model and LoRA adapters...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, 
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4"
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, 
        quantization_config=bnb_config, 
        device_map="auto"
    )
    
    lora_config = LoraConfig(
        r=8, lora_alpha=32, 
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], 
        task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(model, lora_config)

    # Define Training Arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=8,
        num_train_epochs=1,
        learning_rate=1e-4,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none"
    )

    # Initialize Trainer
    trainer = TfidfTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        callbacks=[SaveAtPercentageCallback(args.output_dir)]
    )

    print("Starting Training..")
    trainer.train()
    
    # Final Save
    model.save_pretrained(os.path.join(args.output_dir, "checkpoint_final"))
    print(f"Training complete. Models saved to {args.output_dir}")

if __name__ == "__main__":
    main()