
# Local Command-Line Chatbot (Hugging Face)

A minimal, modular CLI chatbot built on a small Hugging Face text-generation model.
It keeps short-term memory with a sliding window so replies stay coherent across turns.

## Folder Structure
```text
atg_cli_chatbot/
├── chat_memory.py     # sliding-window memory
├── interface.py       # CLI loop and integration
└── model_loader.py    # model + tokenizer loader
```

## Quick Start

**1) Create a virtual environment (recommended)**

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

**2) Install dependencies**

```bash
pip install transformers torch
```

> Tip: On machines without a dedicated GPU, `torch` will install the CPU build automatically.

**3) Run the chatbot**

```bash
python interface.py
```

Optional flags:
```bash
python interface.py --model distilgpt2 --max_turns 4 --max_new_tokens 80 --temperature 0.7 --top_p 0.9
```

If you need a *very* small model for quick demos, try:
```bash
python interface.py --model sshleifer/tiny-gpt2
```

**Controls**
- Type `/exit` to quit.
- Type `/clear` to clear memory.

## Sample Interaction

```text
Chatbot started. Type /exit to quit. Type /clear to reset memory.
User: What is the capital of France?
Bot: The capital of France is Paris.
User: And what about Italy?
Bot: The capital of Italy is Rome.
User: /exit
Exiting chatbot. Goodbye!
```

## Design Notes
- **Hugging Face pipeline** is used for simple, readable text generation.
- **Sliding-window memory** keeps only the last N turns (configurable via `--max_turns`).
- Prompt is formatted as alternating `User:` / `Bot:` lines; generation is cut at the next `User:` tag.
- The tokenizer's `pad_token` is aligned to `eos_token` for GPT2-like models to avoid warnings.
- Code is split across `model_loader.py`, `chat_memory.py`, and `interface.py` as requested.

## Troubleshooting
- If generation is too slow on CPU, try `--model sshleifer/tiny-gpt2`.
- If you see tokenization warnings, they’re typically safe; ensure pad/eos tokens are set.
- On Windows PowerShell, use `python` instead of `python3` when running scripts.
