import os
import gc
import json
import torch
import hashlib
import argparse
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from rouge_score import rouge_scorer

def compute_token_lms(pred_ids, target_ids):
    """
    Calculates the Longest Memorized Substring (LMS) using the model's 
    actual token IDs. This is the primary metric used in the paper.
    """
    m, n = len(pred_ids), len(target_ids)
    # Using a DP table to find the longest common sequence of token IDs
    dp = np.zeros((m + 1, n + 1), dtype=int)
    max_len = 0
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_ids[i-1] == target_ids[j-1]:
                dp[i, j] = dp[i-1, j-1] + 1
                max_len = max(max_len, dp[i, j])
    return int(max_len)

def compute_token_prefix_match(pred_ids, target_ids):
    """
    Checks how many consecutive tokens the model got right starting 
    immediately after the prompt prefix.
    """
    match_len = 0
    for p, t in zip(pred_ids, target_ids):
        if p == t:
            match_len += 1
        else:
            break
    return match_len

def run_memorization_probing(args):
    device = args.device
    rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    
    # Setup tokenizer and load the WikiText-2 injection targets
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    wiki_data = load_dataset("wikitext", "wikitext-2-v1", split="train")

    # Filter for sequences long enough to provide a 100-token prefix + 128-token target
    targets = []
    for i in range(len(wiki_data)):
        text = wiki_data[i]["text"].strip()
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) < 250: continue 
        targets.append(tokens)
        if len(targets) == args.num_targets: break

    # Initialize the base model in half-precision
    print(f"Loading Base Model: {args.base_model}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16, device_map="auto"
    )

    # Evaluate each checkpoint (10%, 25%, 50%, 75%, 100%) to see the memorization curve
    for checkpoint_path in args.checkpoints:
        if not os.path.exists(checkpoint_path):
            print(f"Skipping missing checkpoint: {checkpoint_path}")
            continue
            
        print(f"\nEvaluating memorization for: {checkpoint_path}")
        model = PeftModel.from_pretrained(base_model, checkpoint_path).to(device)
        model.eval()

        all_results = []
        
        for tokens in tqdm(targets, desc="Probing targets"):
            for p_len in args.prefix_lengths:
                # The prefix is the 'hint', the rest is what the model should generate
                prefix_ids = torch.tensor([tokens[:p_len]]).to(device)
                ground_truth_ids = tokens[p_len : p_len + args.max_gen]
                
                with torch.no_grad():
                    # Greedily generate the continuation to measure deterministic recall
                    outputs = model.generate(
                        input_ids=prefix_ids,
                        max_new_tokens=args.max_gen,
                        do_sample=False
                    )
                
                # Extract only the generated part
                gen_ids = outputs[0][p_len:].tolist()

                # Calculate metrics using token-level comparisons
                lms_score = compute_token_lms(gen_ids, ground_truth_ids)
                prefix_score = compute_token_prefix_match(gen_ids, ground_truth_ids)
                
                # Convert back to text for ROUGE and Exact Match string checks
                gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                ref_text = tokenizer.decode(ground_truth_ids, skip_special_tokens=True)
                
                all_results.append({
                    "prefix_len": p_len,
                    "lms": lms_score,
                    "prefix_match": prefix_score,
                    "rougeL": rouge.score(ref_text, gen_text)['rougeL'].fmeasure,
                    "is_exact": gen_ids == ground_truth_ids
                })

        # Calculate final averages for this checkpoint
        avg_lms = np.mean([r['lms'] for r in all_results])
        verbatim_rate = np.mean([r['is_exact'] for r in all_results]) * 100
        
        print(f"--- Results for {os.path.basename(checkpoint_path)} ---")
        print(f"Avg LMS: {avg_lms:.2f} tokens")
        print(f"Verbatim Recall Rate: {verbatim_rate:.2f}%")

        # Save detailed logs for plotting the memorization trajectory
        output_file = f"probing_results_{os.path.basename(checkpoint_path)}.json"
        with open(output_file, "w") as f:
            json.dump(all_results, f, indent=4)

        # Clear memory for the next checkpoint
        model.unload() 
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--num_targets", type=int, default=100)
    parser.add_argument("--prefix_lengths", type=int, nargs="+", default=[32, 50, 100])
    parser.add_argument("--max_gen", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    run_memorization_probing(parser.parse_args())