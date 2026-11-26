# Learn Vayu-28M in 14 Days (Beginner Guide & Incubation Pitch Prep)

You don't need a PhD to understand every single line of **Vayu-28M**. The entire model + training pipeline is only **~800 lines of clean Python**. Follow this 2-week roadmap (~30–45 minutes a day) and you will be able to explain every design choice clearly on a whiteboard.

---

## Week 1: How the Model Thinks (`tokenizer_utils.py` & `model.py`)

### Days 1–2: How Text Becomes Numbers (BPE Tokenization)
- **Read:** `src/tokenizer_utils.py`
- **Core Idea:** Computers can't read English letters directly; they read lists of integer IDs. Instead of splitting by characters (too slow) or whole words (too many rare words), **Byte-Pair Encoding (BPE)** splits text into common sub-word chunks like `"Edge"`, `" AI"`, `"ing"`.
- **Why Vayu uses `vocab_size = 8,192` instead of GPT-4's `100,000`:**
  - Every word in the vocabulary needs a row of 512 weights (`d_model = 512`).
  - `8,192 × 512 = 4.19M` weights. A `50,000` vocab would take `25.6M` weights — leaving almost no brainpower for reasoning in a 28M model!
- **Special ChatML Tokens:** `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<|pad|>`. These tell Vayu when a user finishes speaking and when Vayu should stop generating.
- **Try it:** Open the **8K BPE Token Inspector** in the Web UI (`localhost:8000`) and watch words split into IDs live.

### Days 3–4: Embeddings, Causal Attention & GQA
- **Read:** `Attention` and `KVCache` in `src/model.py`
- **Core Idea:**
  1. `embed_tokens(input_ids)` converts each token ID into a 512-number vector (its "meaning").
  2. **Self-Attention (`Q, K, V`)** lets every word look backward at earlier words to figure out context (e.g., `"it"` refers back to `"robot"`).
  3. **Causal Masking (`mask="causal"`)**: Words can ONLY look at past words, never future words — otherwise the model would cheat during training.
- **Why Grouped-Query Attention (`n_heads=8, n_kv_heads=4`):**
  - Instead of storing 8 separate Key/Value histories per token during chat, Vayu shares 4 Key/Value pairs across 8 Query heads.
  - **Edge AI win:** Cuts KV-cache memory in half during generation!

### Days 5–6: Modern Transformer Upgrades (RoPE, RMSNorm, SwiGLU, Tied Weights)
- **Read:** `RMSNorm`, `SwiGLU`, `TransformerBlock`, `VayuForCausalLM` in `src/model.py`
- **Why Vayu uses Llama-3 style instead of old GPT-2:**
  - **RoPE (`mx.fast.rope`)**: Rotates Q and K vectors by angle based on token position so the model understands word order cleanly.
  - **RMSNorm (`mx.fast.rms_norm`)**: Keeps numbers from exploding/vanishing across 8 layers; faster than LayerNorm because it skips mean-centering.
  - **SwiGLU (`down(silu(gate(x)) * up(x))`)**: A gated feed-forward block that stores factual/linguistic patterns much better per parameter than older ReLU/GELU layers.
  - **Tied Embeddings (`embed_tokens.as_linear`)**: Uses the exact same matrix to turn IDs into vectors at the start AND turn vectors back into word probabilities at the end — saving **4.19M parameters**.

### Day 7: Exact Parameter Math (Practice Counting on a Whiteboard)
Verify Vayu's `27,795,968` parameters yourself:
- Embedding table: `8,192 × 512 = 4,194,304`
- Each of the 8 layers:
  - Attention (`Q, K, V, O`): `512×512 + 512×256 + 512×256 + 512×512 = 786,432`
  - SwiGLU MLP (`gate, up, down`): `3 × (512 × 1,408) = 2,162,688`
  - Two RMSNorms: `2 × 512 = 1,024`
  - Layer total: `2,950,144 × 8 = 23,601,152`
- Final RMSNorm: `512`
- **Total:** `4,194,304 + 23,601,152 + 512 = 27,795,968` (~27.8M)!

---

## Week 2: Training, Chat Tuning & Edge Deployment

### Days 8–9: Data Curation (`prepare_data.py`)
- **Read:** `src/prepare_data.py`
- **Why Two Datasets in Pretraining?**
  - **65% `Cosmopedia-v2` (HuggingFace):** Clean textbook & explainer prose so Vayu writes informative sentences.
  - **35% `TinyStories`:** Simple, rock-solid grammar so a 28M model learns fluent English quickly in ~17 minutes.
- **Why `uint16` `.bin` shards:** Because `vocab_size = 8,192 < 65,535`, each token fits in 2 bytes. 35M tokens = just ~70 MB on disk!

### Days 10–11: Stage 1 Pretraining (`train_pretrain.py`)
- **Read:** `src/train_common.py` and `src/train_pretrain.py`
- **How Training Works in 4 Steps:**
  1. Grab a batch of 16 sequences of 512 tokens (`x`), and the same text shifted right by 1 token (`y`).
  2. Predict the next token for every position -> measure error using **Cross-Entropy Loss** (lower is better; `Perplexity = e^loss`).
  3. **`nn.value_and_grad`** computes which direction to nudge every weight to shrink the error.
  4. **`AdamW` + Cosine LR Schedule** updates the weights in `bfloat16` using Apple M5 GPU Neural Accelerators via `mx.compile`.

### Day 12: Stage 2 Chat SFT & Loss Masking (`train_sft.py`)
- **Read:** `encode_sft_conversation` (`tokenizer_utils.py`) and `masked_cross_entropy` (`train_sft.py`)
- **Why Pretrained Models Can't Chat Yet:** Stage 1 only predicts the next word in articles/stories — it keeps rambling instead of answering questions.
- **SFT Fix:** Train on ChatML dialogues (`Smol-SmolTalk` + `Everyday-Conversations`) with **`loss_mask = 0` on user prompts and `1` on assistant replies**. That forces Vayu to learn ONLY how to answer and emit `<|im_end|>` to stop!

### Day 13: KV-Cache Streaming & 4-Bit Edge Quantization (`generate.py` & `eval_quantize.py`)
- **Read:** `src/generate.py` and `src/eval_quantize.py`
- **KV-Cache:** Without caching, generating token 100 recomputes tokens 1..99 all over again. With `KVCache`, we compute 1 new token per step!
- **4-Bit Quantization (`nn.quantize`):** Compresses 16-bit weights (`~56 MB`) into 4-bit integers + tiny group scale factors (`~15 MB` — ~3.7× smaller!) so Vayu fits in mobile/edge RAM with minimal loss change.

### Day 14: Professor & College Incubator Q&A Cheat-Sheet

| Question They Will Ask | Clear, Confident Answer |
| :--- | :--- |
| **"Why build a 28M model when ChatGPT / Gemini / Llama-8B exist?"** | "Cloud LLMs require internet, cost money per API call, send private data off-device, and can't run on low-RAM edge devices. Vayu is a **27.8M foundational Edge SLM** that compresses to **~15 MB in 4-bit** and runs completely offline on local silicon." |
| **"Why 28M parameters specifically?"** | "In our hardware tests on Apple M5, 27.8M hits the Pareto sweet spot: `8,192` BPE vocab avoids wasting half the weights in the embedding table, and 8 GQA+SwiGLU layers can be pretrained + instruction-tuned from scratch in ~25 minutes while keeping peak training memory near ~3.2 GB." |
| **"Did you fine-tune an existing model or train from scratch?"** | "Trained **100% from scratch** — custom BPE tokenizer, pure MLX Transformer (`src/model.py`), Stage 1 pretraining on ~35M tokens from Hugging Face (`Cosmopedia-v2` + `TinyStories`), Stage 2 Chat SFT with assistant-only loss masking, and 4-bit affine quantization." |
| **"Why does it sometimes get obscure facts wrong?"** | "A 28M model prioritizes **syntactic fluency, formatting, and edge latency** rather than memorizing Wikipedia. In production edge pipelines, small SLMs are paired with local RAG, tool schemas, or domain-specific fine-tuning (medical sensors, IoT logs, offline assistants) where factual grounding comes from local context." |
| **"How do you measure if training actually worked?"** | "Tracked **Validation Cross-Entropy Loss & Perplexity** (`e^loss`) on held-out shards, **BF16 vs INT4 degradation**, **Time-to-First-Token (TTFT)**, and **decode tokens/sec** — all exported in `benchmark_report.json` and plotted live in the UI." |
