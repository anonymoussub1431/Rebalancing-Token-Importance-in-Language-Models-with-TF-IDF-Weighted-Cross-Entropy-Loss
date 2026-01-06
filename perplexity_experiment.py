import os
import math
import argparse
import torch
from tqdm import tqdm
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def get_args():
    parser = argparse.ArgumentParser(description="Evaluate Perplexity on WikiText-2")
    parser.add_argument("--base_model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to LoRA adapter")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()

class EvalDataset(Dataset):
    """Wraps tokenized text into fixed-length blocks for evaluation."""
    def __init__(self, token_ids, block_size):
        self.blocks = []
        for i in range(0, len(token_ids) - block_size, block_size):
            self.blocks.append(token_ids[i : i + block_size])
            
    def __len__(self):
        return len(self.blocks)
        
    def __getitem__(self, idx):
        ids = torch.tensor(self.blocks[idx], dtype=torch.long)
        return {"input_ids": ids, "labels": ids}

@torch.no_grad()
def compute_perplexity(model, dataloader, device):
    """
    Computes the model's fluency by calculating the exponential of the average 
    negative log-likelihood across the entire corpus.
    """
    model.eval()
    loss_fn = CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_tokens = 0

    progress_bar = tqdm(dataloader, desc="Evaluating Fluency", leave=False)
    
    for batch in progress_bar:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids)
        logits = outputs.logits  

        # Align the predictions with the targets (next-token prediction)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        # Aggregate the total cross-entropy loss
        loss = loss_fn(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1)
        )
        
        total_loss += loss.item()
        total_tokens += shift_labels.numel()

    # Calculate average NLL and convert to Perplexity
    avg_nll = total_loss / total_tokens
    perplexity = math.exp(avg_nll)
    return perplexity

def main():
    args = get_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Load the base model and merge the TF-IDF weighted adapters
    print(f"Loading base model: {args.base_model}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, args.checkpoint)
    model.to(args.device)

    print("Loading WikiText-2 validation set...")
    val_data = load_dataset("wikitext", "wikitext-2-v1", split="validation")
    
    # Process the text into a continuous stream of tokens
    full_token_ids = []
    for entry in val_data:
        text = entry["text"].strip()
        if text:
            full_token_ids.extend(tokenizer.encode(text, add_special_tokens=False))

    dataset = EvalDataset(full_token_ids, args.block_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    ppl = compute_perplexity(model, loader, args.device)

    print("\n" + "="*40)
    print(f"Checkpoint: {os.path.basename(args.checkpoint)}")
    print(f"WikiText-2 Perplexity: {ppl:.4f}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()