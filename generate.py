import argparse
import json
from pathlib import Path
import re

from data import describe, load_cartoons


SYSTEM = (
    "I want you to act as a sophisticated reader of The New Yorker Magazine. You are competing in "
    "The New Yorker Cartoon Caption Contest. Your task is to generate funny captions for a cartoon. "
    "Here are some ideas for developing funny captions. First think about characteristics associated "
    "with the objects and people featured in the cartoon. Then consider what are the unusual or absurd "
    "elements in the cartoon. It might help to imagine conversations between the characters. Then think "
    "about funny and non-obvious connections that can be made between the objects and characters. Try to "
    "come up with funny captions that fit the cartoon, but are not too direct. It may be funnier if the "
    "person reading the caption has to think a little bit to get the joke. Next, I will describe a cartoon "
    "image and then you should generate 1 funny caption for the cartoon. Reply with the caption only."
)


def messages(cartoon):
    text = f"description: {cartoon}" if isinstance(cartoon, str) else describe(cartoon)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text + "\nfunny caption:"},
    ]


def clean_caption(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        return ""
    line = re.sub(r"^(funny )?caption\s*[:\-]\s*", "", text.splitlines()[0], flags=re.I)
    return " ".join(line.strip(" \"'“”‘’*").split()[:40])


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--description", help="generate captions for your own comic description")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.k <= args.samples or (args.limit is not None and args.limit < 1):
        parser.error("require 1 <= k <= samples and a positive limit")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    if args.description is not None:
        description = args.description.strip()
        if not description:
            parser.error("--description requires nonempty text")
        contests = [(None, description)]
    else:
        contests = list(load_cartoons(args.data_dir, args.split).items())[:args.limit]

    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = Qwen3_5ForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    results = []
    with torch.inference_mode():
        for number, cartoon in contests:
            torch.manual_seed(args.seed + (number or 0))
            prompt = tokenizer.apply_chat_template(
                messages(cartoon), tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=True, return_tensors="pt",
            ).to(device)
            output = model.generate(
                **prompt, do_sample=True, temperature=0.7, top_p=0.95, top_k=0,
                repetition_penalty=1.15, max_new_tokens=64, num_return_sequences=args.samples,
                pad_token_id=tokenizer.eos_token_id,
            )
            texts = tokenizer.batch_decode(output[:, prompt["input_ids"].shape[1]:], skip_special_tokens=True)
            captions = {}
            for text in texts:
                caption = clean_caption(text)
                if caption:
                    captions.setdefault(caption.casefold(), caption)
            row = {"contest_number": number, "captions": list(captions.values())[:args.k]}
            if number is None:
                row["description"] = cartoon
            results.append(row)

    with args.out.open("x", encoding="utf-8") as out:
        for row in results:
            print(json.dumps(row, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
