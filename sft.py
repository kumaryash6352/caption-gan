import argparse
from math import ceil, isfinite
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data import load_cartoons, load_ranked_captions
from generate import messages


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def examples(tokenizer, data_dir, split, rank_limit):
    cartoons = load_cartoons(data_dir, split)
    prompts = {
        number: tokenizer.apply_chat_template(
            messages(cartoon), tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False,
        )
        for number, cartoon in cartoons.items()
    }
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    rows = []
    for row in load_ranked_captions(data_dir, split, rank_limit):
        caption = " ".join(row["caption"].split()).strip("\"'“”‘’*")
        if caption:
            tokens = tokenizer.encode(caption, add_special_tokens=False) + [end]
            rows.append((prompts[row["contest_number"]], tokens))
    return rows


def caption_loss(model, batch, pad_id, device):
    inputs = [torch.tensor(prompt + caption, dtype=torch.long) for prompt, caption in batch]
    labels = [torch.tensor([-100] * len(prompt) + caption) for prompt, caption in batch]
    ids = pad_sequence(inputs, batch_first=True, padding_value=pad_id).to(device)
    targets = pad_sequence(labels, batch_first=True, padding_value=-100).to(device)[:, 1:]
    mask = torch.arange(ids.shape[1], device=device) < torch.tensor(
        [len(tokens) for tokens in inputs], device=device,
    )[:, None]
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
    keep = targets != -100
    return F.cross_entropy(base.lm_head(hidden[keep]).float(), targets[keep], reduction="sum")


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--rank-limit", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.rank_limit, args.batch_size, args.micro_batch_size) < 1:
        parser.error("epochs, rank limit and batch sizes must be positive")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train = examples(tokenizer, args.data_dir, "train", args.rank_limit)
    dev = examples(tokenizer, args.data_dir, "dev", 20)
    if not train or not dev:
        parser.error("expected captions in train and dev")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    base = Qwen3_5ForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=device)
    model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * ceil(len(train) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / 20) * max(0.0, 1 - step / steps),
    )

    best = float("inf")
    best_adapter = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        for batch in batches(train, args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            count = sum(len(caption) for _, caption in batch)
            for micro in batches(batch, args.micro_batch_size):
                (caption_loss(model, micro, pad_id, device) / count).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            loss = sum(caption_loss(model, batch, pad_id, device).item()
                       for batch in batches(dev, args.micro_batch_size))
        nll = loss / sum(len(caption) for _, caption in dev)
        print(f"epoch {epoch}: dev nll {nll:.4f}", flush=True)
        if isfinite(nll) and nll < best:
            best = nll
            best_adapter = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}

    if best_adapter is None:
        raise RuntimeError("Training produced no finite dev loss")
    set_peft_model_state_dict(model, best_adapter)
    args.out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.out)
    print(f"saved {args.out}: dev nll {best:.4f}")


if __name__ == "__main__":
    main()
