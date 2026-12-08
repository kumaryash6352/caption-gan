import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory


import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextForSequenceClassification

from data import describe, load_cartoons, load_ranked_captions, read_jsonl
from generate import clean_caption, messages
from sft import LORA_TARGETS, batches


STOP = set("""that this with what have from they your about there their would could should just like been were
when will more them then than into only also some very much here even well over such these those because
where which while being does doing done make made know think want really thing things going come back time
said says tell told sure good great right first last never always still something nothing anything everything
someone anyone everyone people need take give look looks looking little maybe actually again other another
dont didnt doesnt cant wont isnt arent wasnt youre theyre thats whats were i'm don't didn't doesn't can't
won't isn't aren't wasn't you're they're that's what's we're it's let's i've you've we've i'll you'll he's
she's there's here's who's mean okay yeah work after before every since until today year years long
either thought least better worse guess probably whole enough around without through away ever kind sort
place part next getting gonna wanna gotta might must shall keep put went goes gets got used use find found""".split())


def template_units(caption):
    words = re.findall(r"[a-z0-9']+", caption.lower())
    return ({" ".join(words[i:i + 3]) for i in range(len(words) - 2)}
            | {"w:" + w for w in words if len(w) >= 4 and w not in STOP})


class Templates:
    """Recent captions, to penalize trigrams and content words reused across many other cartoons."""

    def __init__(self, size=2048):
        self.window, self.counts = deque(maxlen=size), Counter()

    def add(self, number, caption):
        if len(self.window) == self.window.maxlen:
            old_number, old = self.window[0]
            for unit in template_units(old):
                self.counts[unit] -= 1
                self.counts[old_number, unit] -= 1
        self.window.append((number, caption))
        for unit in template_units(caption):
            self.counts[unit] += 1
            self.counts[number, unit] += 1

    def severity(self, number, caption):
        """0 to 1: the largest share of recent captions for other cartoons that share a unit with this one."""
        worst = 0.0
        for unit in template_units(caption) if self.window else ():
            share = (self.counts[unit] - self.counts[number, unit]) / len(self.window)
            lo, hi = (0.01, 0.04) if unit.startswith("w:") else (0.03, 0.25)
            worst = max(worst, min(1.0, max(0.0, (share - lo) / (hi - lo))))
        return worst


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


def advantages(scores, captions, dup_penalty=1.0):
    scores = scores.clone()
    span = scores.max() - scores.min() + 1
    seen = set()
    for i, caption in enumerate(captions):
        key = caption.casefold()
        if not key or len(caption.split()) > 30:
            scores[i] -= span
        elif key in seen:
            scores[i] -= dup_penalty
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
    parser.add_argument("--sft", type=Path, help="SFT adapter to start from; omit to start from the base model")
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
    parser.add_argument("--disc-device", help="device for the discriminator, e.g. cuda:1 (default: same as generator)")
    parser.add_argument("--disc-lr", type=float, default=1e-5)
    parser.add_argument("--real-top", type=int, default=30, help="human captions ranked above this count as real")
    parser.add_argument("--kl", type=float, default=0.02)
    parser.add_argument("--dup-penalty", type=float, default=1.0)
    parser.add_argument("--template-penalty", type=float, default=0.0,
                        help="max penalty for phrases reused across other cartoons")
    parser.add_argument("--length-match", action="store_true",
                        help="pair each generated caption with a real caption of similar length")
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
    disc_device = args.disc_device or device
    cartoons = load_cartoons(args.data_dir, "train")
    top = defaultdict(list)
    for row in load_ranked_captions(args.data_dir, "train", args.real_top):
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

    def real_for(number, caption):
        if not args.length_match:
            return rng.choice(top[number])
        words = len(caption.split())
        return rng.choice(sorted(top[number], key=lambda h: (abs(len(h.split()) - words), rng.random()))[:3])

    dtok = AutoTokenizer.from_pretrained(args.disc_model, padding_side="left")
    disc = Qwen3_5TextForSequenceClassification.from_pretrained(
        args.disc_model, num_labels=1, dtype=torch.bfloat16, device_map=disc_device,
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
    dopt = torch.optim.AdamW([p for p in disc.parameters() if p.requires_grad], lr=args.disc_lr)

    def score(texts):
        inputs = dtok(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=384).to(disc_device)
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
    if args.sft:
        gen = PeftModel.from_pretrained(base, args.sft, is_trainable=True)
        gen.load_adapter(args.sft, adapter_name="reference")
        gen.set_adapter("default")
    else:  # fresh LoRA; the KL reference is the base model
        gen = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    templates = Templates()
    gen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    gparams = [p for p in gen.parameters() if p.requires_grad]
    gopt = torch.optim.AdamW(gparams, lr=1e-5, weight_decay=0.0)

    for step in range(1, args.steps + 1):
        rollout, pairs, new = [], [], []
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
                scores = torch.cat([score(b) for b in batches(fake, args.micro_batch)])
                if args.template_penalty:
                    scores -= args.template_penalty * torch.tensor(
                        [templates.severity(number, c) for c in captions], device=scores.device)
                rewards = advantages(scores, captions, args.dup_penalty).to(device)
                rollout.append((prompt, completions, rewards))
                pairs.extend((disc_text(number, real_for(number, c)), f) for c, f in zip(captions, fake))
                new.extend((number, c) for c in captions if c)
        for number, caption in new:
            templates.add(number, caption)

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
                if args.sft:
                    gen.set_adapter("reference")
                    with torch.no_grad():
                        reference = completion_logps(gen, prompt, chunk, pad)
                    gen.set_adapter("default")
                else:
                    with torch.no_grad(), gen.disable_adapter():
                        reference = completion_logps(gen, prompt, chunk, pad)
                logp = completion_logps(gen, prompt, chunk, pad)
                ratio = (logp - logp.detach()).exp()
                delta = (reference - logp).clamp(-20, 20)
                loss = (-reward * ratio + args.kl * (delta.exp() - delta - 1)).sum() / count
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
