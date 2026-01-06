import math
import torch
from collections import Counter, deque
from transformers import Trainer

class TfidfLossTrainer(Trainer):
    def __init__(self, *args, K=16, **kwargs):
        super().__init__(*args, **kwargs)
        self.K = K
        # The buffer stores sets of unique tokens per sequence.
        # N = B * K, so we maintain a deque of max len N.
        self.sequence_buffer = deque()
        self.initialized_buffer_size = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        input_ids = inputs["input_ids"]
        labels = inputs["labels"]
        attention_mask = inputs["attention_mask"]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        # 1. Shift for causal language modeling
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        
        # Create mask for valid (non-padding) tokens 
        mask = (shift_labels != -100)
        M = mask.sum()

        # 2. Standard Cross-Entropy (per-token)
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        raw_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        ).view(shift_labels.size())

        # 3. Update Buffer for DF
        # Set maxlen dynamically based on current batch size B if not already set
        if not self.initialized_buffer_size:
            B = shift_labels.size(0)
            self.sequence_buffer = deque(maxlen=B * self.K)
            self.initialized_buffer_size = True

        # Add unique tokens for each sequence in the current batch to the buffer
        for seq in shift_labels:
            valid_tokens = seq[seq != -100].tolist()
            if valid_tokens:
                self.sequence_buffer.append(set(valid_tokens))

        N = len(self.sequence_buffer)

        # 4. Term Frequency (TF)
        # Calculate local TF for each sequence in the batch
        tf_weights = torch.zeros_like(shift_labels, dtype=torch.float)
        for b in range(shift_labels.size(0)):
            seq_list = shift_labels[b][mask[b]].tolist()
            counts = Counter(seq_list)
            for s in range(shift_labels.size(1)):
                if mask[b, s]:
                    token = shift_labels[b, s].item()
                    tf_weights[b, s] = counts[token]

        # 5. Document Frequency (DF) and IDF
        # Calculate DF for current batch tokens using the moving buffer
        unique_tokens = torch.unique(shift_labels[mask]).tolist()
        df_map = {t: 0 for t in unique_tokens}
        for seq_set in self.sequence_buffer:
            for t in unique_tokens:
                if t in seq_set:
                    df_map[t] += 1

        # Smooth IDF: log((1+N)/(1+df)) + 1
        idf_weights = torch.zeros_like(shift_labels, dtype=torch.float)
        for b in range(shift_labels.size(0)):
            for s in range(shift_labels.size(1)):
                if mask[b, s]:
                    token = shift_labels[b, s].item()
                    df_v = df_map[token]
                    idf_weights[b, s] = math.log((1 + N) / (1 + df_v)) + 1

        # 6. Weight Normalization 
        # Raw weights w' = tf * idf
        w_prime = tf_weights * idf_weights
        
        # Rescale to unit mean across non-padding tokens (M) in the mini-batch
        # w_i = w'_i / (sum(w'_j) / M)
        batch_mean_w_prime = w_prime[mask].sum() / M
        normalized_weights = w_prime / (batch_mean_w_prime + 1e-8)

        # 7. Final Weighted Loss
        weighted_loss = (raw_loss * normalized_weights * mask).sum() / M

        return (weighted_loss, outputs) if return_outputs else weighted_loss