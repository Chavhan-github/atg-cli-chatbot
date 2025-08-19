
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

DEFAULT_MODEL = "distilgpt2"  # You can swap to "sshleifer/tiny-gpt2" for ultra-fast demos

def load_model(model_name: str = DEFAULT_MODEL, device: str | None = None, torch_dtype=None):
    """
    Load a small Hugging Face causal LM and return a text-generation pipeline.
    Args:
        model_name: HF model id
        device: "cpu", "cuda", "mps", or None to auto-detect
        torch_dtype: optionally set dtype (e.g., torch.float16 on GPU)
    """
    # Auto-select device if not provided
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Many GPT2-like models don't have a pad token; align to eos_token to avoid warnings
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)

    gen = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if device == "cuda" else -1,  # pipeline uses int index for cuda, -1 for cpu/mps
    )
    return gen, tokenizer
