import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory


import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextForSequenceClassification

from data import describe, load_cartoons, load_ranked_captions, read_jsonl
from generate import clean_caption, messages
from sft import LORA_TARGETS, batches


def rank_step(score, optimizer, pairs, micro_batch):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for batch in batches(pairs, micro_batch):
        chosen, rejected = zip(*batch)
        good, bad = score(chosen + rejected).chunk(2)
        loss = F.softplus(bad - good).sum() / len(pairs)
        loss.backward()
        total += loss.item()
    optimizer.step()
    return total


def completion_logps(model, prompt, completions, pad_id):
    device = next(model.parameters()).device
    ids = pad_sequence([torch.tensor(prompt + c) for c in completions],
                       batch_first=True, padding_value=pad_id).to(device)
    lengths = torch.tensor([len(prompt) + len(c) for c in completions], device=device)
    mask = torch.arange(ids.shape[1], device=device) < lengths[:, None]
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    keep = mask[:, len(prompt):]
    logits = base.lm_head(hidden[:, len(prompt) - 1:-1][keep]).float()
    targets = ids[:, len(prompt):][keep]
    return -F.cross_entropy(logits, targets, reduction="none")


def advantages(scores, captions):
    scores = scores.clone()
    span = scores.max() - scores.min() + 1
    seen = set()
    for i, caption in enumerate(captions):
        key = caption.casefold()
        if not key or len(caption.split()) > 30:
            scores[i] -= span
        elif key in seen:
            scores[i] -= 1
        seen.add(key)
    return (scores - scores.mean()) / (scores.std(unbiased=False) + 1e-4)


def save_checkpoint(out, step, generator, discriminator):
    with TemporaryDirectory(dir=out) as tmp:
        checkpoint = Path(tmp) / "checkpoint"
        generator.save_pretrained(checkpoint / "generator", selected_adapters=["default"])
        discriminator.save_pretrained(checkpoint / "discriminator")
        checkpoint.rename(out / f"step-{step:04d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--sft", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--disc-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--disc-adapter", type=Path)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--prompts", type=int, default=32)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.warmup_steps is None:
        args.warmup_steps = 0 if args.disc_adapter else 1500
    if (min(args.steps, args.prompts, args.micro_batch, args.max_new_tokens, args.save_every) < 1
            or args.group < 2 or args.warmup_steps < 0):
        parser.error("use positive sizes, group >= 2 and nonnegative warmup steps")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cartoons = load_cartoons(args.data_dir, "train")
    top = defaultdict(list)
    for row in load_ranked_captions(args.data_dir, "train", 30):
        caption = row["caption"].strip()
        if caption:
            top[row["contest_number"]].append(caption)
    ids = sorted(cartoons.keys() & top.keys())
    preferences = [
        (p["contest_number"], p["chosen"], p["rejected"])
        for p in read_jsonl(args.data_dir / "pairs_train.jsonl")
        if p["contest_number"] in cartoons
    ]
    if not preferences or args.prompts > len(ids):
        parser.error("need train preference pairs and enough cartoons with ranked captions")

    scenes = {number: describe(cartoon) for number, cartoon in cartoons.items()}

    def disc_text(number, caption):
        return scenes[number] + "\nfunny caption: " + caption

    def anchors(count):
        return [(disc_text(number, a), disc_text(number, b))
                for number, a, b in rng.choices(preferences, k=count)]

    dtok = AutoTokenizer.from_pretrained(args.disc_model, padding_side="left")
    disc = Qwen3_5TextForSequenceClassification.from_pretrained(
        args.disc_model, num_labels=1, dtype=torch.bfloat16, device_map=device,
    )
    disc.config.pad_token_id = dtok.pad_token_id
    if args.disc_adapter:
        disc = PeftModel.from_pretrained(disc, args.disc_adapter, is_trainable=True)
    else:
        disc = get_peft_model(disc, LoraConfig(
            r=16, lora_alpha=32,
            target_modules=LORA_TARGETS + ["in_proj_qkv", "in_proj_z", "out_proj"],
            task_type="SEQ_CLS",
        ))
    disc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    dopt = torch.optim.AdamW([p for p in disc.parameters() if p.requires_grad], lr=1e-5)

    def score(texts):
        inputs = dtok(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=384).to(device)
        return disc(**inputs, use_cache=False).logits.squeeze(-1).float()

    args.out.mkdir(parents=True)
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    disc.train()
    for step in range(1, args.warmup_steps + 1):
        loss = rank_step(score, dopt, anchors(32), args.micro_batch)
        if step % 100 == 0 or step == args.warmup_steps:
            print(f"discriminator warmup {step}: {loss:.4f}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    end = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else end
    base = Qwen3_5ForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=device)
    gen = PeftModel.from_pretrained(base, args.sft, is_trainable=True)
    gen.load_adapter(args.sft, adapter_name="reference")
    gen.set_adapter("default")
    gen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    gparams = [p for p in gen.parameters() if p.requires_grad]
    gopt = torch.optim.AdamW(gparams, lr=1e-5, weight_decay=0.0)

    for step in range(1, args.steps + 1):
        rollout, pairs = [], []
        gen.eval()
        disc.eval()
        with torch.no_grad():
            for number in rng.sample(ids, args.prompts):
                prompt = tok.apply_chat_template(
                    messages(cartoons[number]), tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=False,
                )
                tokens = gen.generate(
                    torch.tensor([prompt], device=device), do_sample=True, temperature=1.0,
                    top_p=1.0, top_k=0, eos_token_id=end, pad_token_id=pad,
                    num_return_sequences=args.group, max_new_tokens=args.max_new_tokens,
                )[:, len(prompt):].tolist()
                completions = [c[:c.index(end) + 1] if end in c else c for c in tokens]
                captions = [clean_caption(t) for t in tok.batch_decode(completions, skip_special_tokens=True)]
                fake = [disc_text(number, c or "(no caption)") for c in captions]
                rewards = advantages(torch.cat([score(b) for b in batches(fake, args.micro_batch)]), captions)
                rollout.append((prompt, completions, rewards))
                pairs.extend((disc_text(number, rng.choice(top[number])), caption) for caption in fake)

        count = sum(len(c) for _, completions, _ in rollout for c in completions)
        gopt.zero_grad(set_to_none=True)
        g_loss = 0.0
        gen.train()
        for prompt, completions, rewards in rollout:
            for offset in range(0, len(completions), args.micro_batch):
                chunk = completions[offset:offset + args.micro_batch]
                reward = rewards[offset:offset + len(chunk)].repeat_interleave(
                    torch.tensor([len(c) for c in chunk], device=device),
                )
                gen.set_adapter("reference")
                with torch.no_grad():
                    reference = completion_logps(gen, prompt, chunk, pad)
                gen.set_adapter("default")
                logp = completion_logps(gen, prompt, chunk, pad)
                ratio = (logp - logp.detach()).exp()
                delta = (reference - logp).clamp(-20, 20)
                loss = (-reward * ratio + 0.02 * (delta.exp() - delta - 1)).sum() / count
                loss.backward()
                g_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(gparams, 1.0, error_if_nonfinite=True)
        gopt.step()

        disc.train()
        d_loss = rank_step(score, dopt, pairs + anchors(len(pairs)), args.micro_batch)
        print(json.dumps({"step": step, "g_loss": g_loss, "d_loss": d_loss}), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(args.out, step, gen, disc)


if __name__ == "__main__":
    main()
