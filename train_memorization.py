import os
import math
import random
import torch
from collections import deque, Counter
from tqdm import tqdm
from datasets import load_dataset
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

class TfidfLossTrainer(Trainer):
    """
    This trainer implements the TF-IDF weighted cross-entropy loss. It uses a 
    sliding buffer to maintain lexical statistics across multiple mini-batches, 
    allowing the model to identify and prioritize informative tokens in real-time.
    """
    def __init__(self, *args, K=16, **kwargs):
        super().__init__(*args, **kwargs)
        self.K = K
        self.sequence_buffer = deque()
        self.initialized_buffer_size = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        # Align logits and labels for causal language modeling
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        
        # Identify valid tokens that aren't part of the padding
        mask = (shift_labels != -100)
        num_valid_tokens = mask.sum()

        # Calculate standard per-token cross-entropy loss
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        token_losses = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        ).view(shift_labels.size())

        # Dynamically set the buffer size based on the batch size B and multiplier K
        if not self.initialized_buffer_size:
            batch_size = shift_labels.size(0)
            self.sequence_buffer = deque(maxlen=batch_size * self.K)
            self.initialized_buffer_size = True

        # Update the sliding buffer with sets of unique tokens from the current batch
        for sequence in shift_labels:
            unique_in_seq = set(sequence[sequence != -100].tolist())
            if unique_in_seq:
                self.sequence_buffer.append(unique_in_seq)

        # N represents the total number of sequences currently in our statistics window
        N = len(self.sequence_buffer)

        # Compute Term Frequency (TF) for each token within its local context sequence
        tf_weights = torch.zeros_like(shift_labels, dtype=torch.float)
        for i in range(shift_labels.size(0)):
            seq_list = shift_labels[i][mask[i]].tolist()
            counts = Counter(seq_list)
            for token, count in counts.items():
                tf_weights[i][shift_labels[i] == token] = count

        # Compute Document Frequency (DF) across the accumulation buffer
        current_tokens = torch.unique(shift_labels[mask]).tolist()
        df_counts = {token: 0 for token in current_tokens}
        for sequence_set in self.sequence_buffer:
            for token in current_tokens:
                if token in sequence_set:
                    df_counts[token] += 1

        # Apply smoothed IDF and combine with TF to get raw weights
        raw_weights = torch.zeros_like(shift_labels, dtype=torch.float)
        for token in current_tokens:
            # Smoothed IDF formula: log((1 + N) / (1 + df)) + 1
            idf = math.log((1 + N) / (1 + df_counts[token])) + 1.0
            raw_weights[shift_labels == token] = tf_weights[shift_labels == token] * idf

        # Perform Unit-Mean Normalization to keep the global gradient scale consistent
        # This allows us to use standard learning rates without instability
        avg_weight = raw_weights[mask].sum() / (num_valid_tokens + 1e-8)
        normalized_weights = raw_weights / (avg_weight + 1e-8)

        # The final objective is the weighted average of the token-level losses
        weighted_loss = (token_losses * normalized_weights * mask).sum() / (num_valid_tokens + 1e-8)

        return (weighted_loss, outputs) if return_outputs else weighted_loss

class SaveAtPercentageCallback(TrainerCallback):
    """
    Saves the model at specific intervals (10%, 25%, 50%, 75%, and 100%) to 
    track how memorization develops throughout the training process.
    """
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.milestones = [0.10, 0.25, 0.50, 0.75, 1.0]
        self.completed = set()

    def on_step_end(self, args, state, control, **kwargs):
        if state.max_steps <= 0: return
        
        current_progress = state.global_step / state.max_steps
        for milestone in self.milestones:
            if current_progress >= milestone and milestone not in self.completed:
                label = int(milestone * 100)
                checkpoint_path = os.path.join(self.output_dir, f"checkpoint_{label}pct")
                kwargs['model'].save_pretrained(checkpoint_path)
                self.completed.add(milestone)

def prepare_memorization_dataset(tokenizer, block_size=256):
    """
    Constructs a training set by sampling 20,000 base sequences and injecting 
    100 target sequences, each repeated 10 times to simulate verbatim data duplication.
    """
    print("Loading base corpus from the Pile...")
    base_dataset = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True)
    wiki_targets = load_dataset("wikitext", "wikitext-2-v1", split="train")
    
    # Accumulate 20,000 base sequences as described in the experimental setup
    all_tokens = []
    for i, entry in tqdm(enumerate(base_dataset), total=20000, desc="Collecting base sequences"):
        all_tokens.extend(tokenizer.encode(entry["text"], add_special_tokens=False))
        if i >= 19999: break

    # Inject repeated target sequences at random intervals
    print("Injecting 10x repeated targets...")
    for i in range(100):
        target_tokens = tokenizer.encode(wiki_targets[i]["text"], add_special_tokens=False)
        if len(target_tokens) < 50: continue
        
        for _ in range(10):
            injection_point = random.randint(0, len(all_tokens))
            all_tokens[injection_point:injection_point] = target_tokens
            
    # Package tokens into fixed-size blocks for causal modeling
    dataset_blocks = []
    for i in range(0, len(all_tokens) - block_size, block_size):
        chunk = all_tokens[i : i + block_size]
        dataset_blocks.append({"input_ids": chunk, "labels": chunk})
    
    return dataset_blocks

def run_training():
    set_seed(42)
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    results_path = "./tfidf_memorization_results"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Build the dataset using the 20k-sequence injection framework
    train_data = prepare_memorization_dataset(tokenizer)

    # Initialize the model with 4-bit quantization and LoRA adapters
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True, 
        bnb_4bit_compute_dtype=torch.bfloat16, 
        bnb_4bit_quant_type="nf4"
    )
    
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quant_config)
    
    peft_config = LoraConfig(
        r=8, 
        lora_alpha=32, 
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], 
        task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(model, peft_config)

    # Configure training parameters
    args = TrainingArguments(
        output_dir=results_path,
        per_device_train_batch_size=8,
        num_train_epochs=1,
        learning_rate=1e-4,
        bf16=True,
        save_strategy="no",
        logging_steps=20,
        report_to="none"
    )

    # Execute training with the custom TF-IDF objective
    trainer = TfidfLossTrainer(
        model=model,
        args=args,
        train_dataset=train_data,
        callbacks=[SaveAtPercentageCallback(results_path)]
    )

    print("Beginning TF-IDF weighted training...")
    trainer.train()

if __name__ == "__main__":
    run_training()