# Rebalancing Token Importance with TF-IDF Weighted Loss

This repository provides the official implementation of **TF-IDF Weighted Cross-Entropy Loss**. This method addresses the "uniform weighting" problem in standard Language Model training, where frequent, low-information tokens dominate gradient updates and encourage verbatim memorization of surface-level text.

By rebalancing gradients using online TF-IDF statistics, we emphasize semantically dense tokens and significantly reduce the length of memorized substrings (LMS) without sacrificing model fluency or downstream utility.

---

## Files

The repository is organized to facilitate the reproduction of the experiments described in the paper:

1.  **`tfidf_trainer.py`**: The core implementation of the `TfidfLossTrainer`. It overrides the standard Hugging Face loss calculation to include **Buffer-Averaged TF-IDF** and **Unit-Mean Normalization**.
2.  **`example_usage.py`**: A minimal script demonstrating how to wrap a standard `transformers` training loop with the TF-IDF objective.
3.  **`train_memorization.py`**: Implements the controlled "10x Injection Environment." It uses 20,000 base sequences from the Pile and injects 100 targets repeated 10 times, saving checkpoints at 10%, 25%, 50%, 75%, and 100% of training.
4.  **`evaluate_memorization.py`**: Probes the trained checkpoints using prefixes of 32, 50, and 100 tokens. It calculates **Longest Memorized Substring (LMS)** and **Verbatim Recall** rates using token-level matching.
5.  **`perplexity_experiment.py`**: Evaluates the model's linguistic utility by measuring Perplexity (PPL) and Negative Log-Likelihood (NLL) on the WikiText-2 validation set.
6.  **`summarization_experiment.py`**: Tests downstream abstractive capabilities on the **CNN/DailyMail** dataset, reporting ROUGE-1/2/L and BERTScore.
7.  **`qa_experiment.py`**: Benchmarks the model on Question Answering tasks to verify that information-weighted training preserves general factual knowledge.

