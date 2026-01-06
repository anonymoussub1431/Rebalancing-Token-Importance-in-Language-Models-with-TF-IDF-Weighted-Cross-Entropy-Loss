"""
Mitigating Verbatim Memorization in Summarization via TF-IDF Weighted Loss.
Dataset: CNN/DailyMail 3.0.0 | Model: TinyLlama-1.1B
Evaluation: ROUGE-1/2/L and BERTScore
"""

import os
import json
import math
import torch
import torch.nn as nn
from collections import Counter, deque
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
    set_seed
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
import evaluate
from tqdm import tqdm

# Hard-coded isolation for GPU 1 to ensure environmental reproducibility
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
set_seed(42)

# ========================================
# TF-IDF Re-weighted Loss Engine
# ========================================

class TfidfLossTrainer(Trainer):
    """
    Implements a custom loss objective where token gradients are scaled by 
    online TF-IDF statistics. A sliding sequence buffer is maintained to 
    approximate document frequency (DF) across recent training steps.
    """
    def __init__(self, *args, K=16, **kwargs):
        super().__init__(*args, **kwargs)
        self.K = K  # Buffer multiplier for DF estimation
        self.sequence_buffer = deque()
        self.initialized_buffer = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        
        # Shift-alignment for causal sequence modeling
        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        
        mask = (shift_labels != -100)
        supervised_tokens_count = mask.sum()

        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        raw_token_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        ).view(shift_labels.size())

        # Buffer initialization for longitudinal IDF approximation
        if not self.initialized_buffer:
            batch_size = shift_labels.size(0)
            self.sequence_buffer = deque(maxlen=batch_size * self.K)
            self.initialized_buffer = True

        # Update sliding window with unique tokens per document in the batch
        for seq in shift_labels:
            valid_ids = seq[seq != -100].tolist()
            if valid_ids:
                self.sequence_buffer.append(set(valid_ids))

        num_docs_in_buffer = len(self.sequence_buffer)

        # Token-wise TF (Term Frequency) calculation per sequence
        tf_map = torch.zeros_like(shift_labels, dtype=torch.float)
        for b in range(shift_labels.size(0)):
            active_seq = shift_labels[b][mask[b]].tolist()
            counts = Counter(active_seq)
            for s in range(shift_labels.size(1)):
                if mask[b, s]:
                    tf_map[b, s] = counts[shift_labels[b, s].item()]

        # Online DF (Document Frequency) calculation via buffer lookup
        target_tokens = torch.unique(shift_labels[mask]).tolist()
        df_lookup = {t: 0 for t in target_tokens}
        for seq_set in self.sequence_buffer:
            for t in target_tokens:
                if t in seq_set:
                    df_lookup[t] += 1

        idf_map = torch.zeros_like(shift_labels, dtype=torch.float)
        for b in range(shift_labels.size(0)):
            for s in range(shift_labels.size(1)):
                if mask[b, s]:
                    tid = shift_labels[b, s].item()
                    # Smooth IDF formulation: ln((1+N)/(1+DF)) + 1
                    idf_map[b, s] = math.log((1 + num_docs_in_buffer) / (1 + df_lookup[tid])) + 1

        # Unit-Mean Normalization to preserve gradient scale relative to CE
        w_unnormalized = tf_map * idf_map
        batch_mean = w_unnormalized[mask].sum() / (supervised_tokens_count + 1e-8)
        w_norm = w_unnormalized / (batch_mean + 1e-8)

        weighted_loss = (raw_token_loss * w_norm * mask).sum() / (supervised_tokens_count + 1e-8)
        return (weighted_loss, outputs) if return_outputs else weighted_loss



# ========================================
# Data Processing Utilities
# ========================================

def preprocess_summarization(example, tokenizer):
    """
    Formats CNN/DM highlights into a supervised signal. 
    Labels are masked for the 'summarize:' prompt to focus backprop 
    exclusively on the abstractive summary generation.
    """
    prompt = f"summarize: {example['article']}\n\nSummary: "
    target = example["highlights"]
    
    source_enc = tokenizer(prompt, max_length=1024, truncation=True)
    target_enc = tokenizer(target, max_length=128, truncation=True).input_ids
    
    input_ids = source_enc["input_ids"] + target_enc + [tokenizer.eos_token_id]
    # Gradient masking: -100 ignores the prompt tokens during loss calculation
    labels = ([-100] * len(source_enc["input_ids"])) + target_enc + [tokenizer.eos_token_id]
    
    return {
        "input_ids": input_ids, 
        "labels": labels, 
        "attention_mask": [1] * len(input_ids)
    }

# ========================================
# Training and Evaluation Orchestration
# ========================================

def main():
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Dataset Preparation (Full Corpus)
    dataset = load_dataset("cnn_dailymail", "3.0.0")
    train_ds = dataset["train"].map(lambda x: preprocess_summarization(x, tokenizer), remove_columns=dataset["train"].column_names)
    val_ds = dataset["validation"].map(lambda x: preprocess_summarization(x, tokenizer), remove_columns=dataset["validation"].column_names)

    # 4-bit Quantization and LoRA Configuration
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map={"": 0})
    base = prepare_model_for_kbit_training(base)
    
    peft_config = LoraConfig(
        r=8, lora_alpha=16, 
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05, task_type="CAUSAL_LM"
    )
    model = get_peft_model(base, peft_config)

    # Configuration for longitudinal training stability
    t_args = TrainingArguments(
        output_dir="./summarization_experiment_results",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4, # Stabilizes IDF variance across 16-sample virtual batches
        num_train_epochs=1,
        learning_rate=2e-4,
        logging_steps=100,
        save_strategy="steps",
        save_steps=1000,
        evaluation_strategy="steps",
        eval_steps=1000,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        report_to="none"
    )

    trainer = TfidfLossTrainer(
        model=model,
        args=t_args,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True),
        K=16
    )

    trainer.train()

    # Post-training Evaluation on ROUGE and BERTScore
    rouge = evaluate.load("rouge")
    bertscore = evaluate.load("bertscore")
    model.eval()

    eval_metrics = {"rouge1": [], "rouge2": [], "rougeL": [], "bertscore_f1": []}
    subset_indices = range(500)
    
    for idx in tqdm(subset_indices, desc="Final Metric Computation"):
        item = dataset["validation"][idx]
        prompt = f"summarize: {item['article']}\n\nSummary: "
        reference = item["highlights"]
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        
        # Remove prompt tokens from output to calculate pure summary metrics
        pred_ids = gen_ids[0][inputs.input_ids.shape[-1]:]
        prediction = tokenizer.decode(pred_ids, skip_special_tokens=True)

        r_res = rouge.compute(predictions=[prediction], references=[reference])
        b_res = bertscore.compute(predictions=[prediction], references=[reference], lang="en")

        eval_metrics["rouge1"].append(r_res["rouge1"])
        eval_metrics["rouge2"].append(r_res["rouge2"])
        eval_metrics["rougeL"].append(r_res["rougeL"])
        eval_metrics["bertscore_f1"].append(b_res["f1"][0])

    # Log normalized aggregate results
    final_output = {k: round(sum(v) / len(v), 4) for k, v in eval_metrics.items()}
    with open("tfidf_summarization_metrics.json", "w") as f:
        json.dump(final_output, f, indent=4)
    

if __name__ == "__main__":
    main()