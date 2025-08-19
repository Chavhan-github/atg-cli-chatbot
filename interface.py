
import argparse
from model_loader import load_model, DEFAULT_MODEL
from chat_memory import ChatMemory

def generate_reply(pipeline, prompt: str, prompt_len: int, max_new_tokens=80, temperature=0.7, top_p=0.9):
    # Use pipeline to generate completion and slice off the prompt
    outputs = pipeline(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=pipeline.tokenizer.pad_token_id,
        eos_token_id=pipeline.tokenizer.eos_token_id,
    )
    full = outputs[0]["generated_text"]
    completion = full[prompt_len:]
    # Heuristic: stop at the next "User:" to avoid the model fabricating the next turn
    stop_tokens = ["\nUser:", "\n\nUser:", "\nUser"]
    cut = len(completion)
    for tok in stop_tokens:
        idx = completion.find(tok)
        if idx != -1:
            cut = min(cut, idx)
    return completion[:cut].strip()

def main():
    parser = argparse.ArgumentParser(description="Local CLI Chatbot (Hugging Face)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HF model id (default: distilgpt2)")
    parser.add_argument("--max_turns", type=int, default=4, help="Sliding window size (turns)")
    parser.add_argument("--max_new_tokens", type=int, default=80, help="Max new tokens per reply")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9, help="Nucleus sampling p")
    args = parser.parse_args()

    print(f"Loading model '{args.model}' ...")
    generator, tokenizer = load_model(args.model)
    memory = ChatMemory(max_turns=args.max_turns)

    print("Chatbot started. Type /exit to quit. Type /clear to reset memory.")
    while True:
        try:
            user_input = input("User: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chatbot. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "/exit":
            print("Exiting chatbot. Goodbye!")
            break

        if user_input.lower() == "/clear":
            memory.clear()
            print("Memory cleared.")
            continue

        prompt = memory.build_prompt(user_input)
        reply = generate_reply(
            generator,
            prompt,
            prompt_len=len(prompt),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        print(f"Bot: {reply}")
        memory.add_turn(user_input, reply)

if __name__ == "__main__":
    main()
