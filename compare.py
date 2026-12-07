import argparse
from itertools import combinations
import json
from pathlib import Path

from data import describe, load_cartoons, read_jsonl


SYSTEMS = ("base", "sft", "gan")
PAIRS = list(combinations(SYSTEMS, 2))


def load_groups(path):
    groups = {}
    for row in read_jsonl(path):
        number = row.get("contest_number")
        captions = row.get("captions")
        if type(number) is not int:
            raise ValueError(f"{path}: expected an integer contest_number")
        if number in groups:
            raise ValueError(f"{path}: duplicate contest {number}")
        if not isinstance(captions, list) or not captions or not all(
            isinstance(caption, str) and caption.strip() for caption in captions
        ):
            raise ValueError(f"{path}: contest {number} needs a nonempty list of captions")
        groups[number] = captions
    if not groups:
        raise ValueError(f"{path}: no caption groups")
    return groups


class Judge:
    def __init__(self, model):
        import torch
        from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.answer_ids = []
        for letter in ("A", "B"):
            variants = [self.tokenizer.encode(prefix + letter, add_special_tokens=False) for prefix in ("", " ")]
            answer_ids = sorted({ids[0] for ids in variants if len(ids) == 1})
            if not answer_ids:
                raise ValueError(f"judge tokenizer has no single-token answer for {letter}")
            self.answer_ids.append(answer_ids)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Gemma4ForConditionalGeneration.from_pretrained(
            model, dtype=torch.bfloat16, device_map=device,
        ).eval()

    def __call__(self, cartoon, group_a, group_b):
        prompt = (
            "You are judging The New Yorker Cartoon Caption Contest. "
            "Choose the group of captions that is funnier and fits the cartoon. "
            "Answer with only A or B.\n\n"
            f"{describe(cartoon)}\n\n"
            f"Group A: {json.dumps(group_a, ensure_ascii=False)}\n"
            f"Group B: {json.dumps(group_b, ensure_ascii=False)}\n"
            "Which group is funnier? Answer:"
        )
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1].float()
            a, b = (logits[ids].logsumexp(dim=0) for ids in self.answer_ids)
            return (a - b).item()


def main():
    parser = argparse.ArgumentParser(description="Compare caption groups with a blinded Gemma 4 judge.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    for system in SYSTEMS:
        parser.add_argument(f"--{system}", type=Path, required=True, help=f"{system} generation JSONL")
    parser.add_argument("--judge", default="google/gemma-4-31B-it", help="Gemma 4 checkpoint or local path")
    parser.add_argument("--out", type=Path, required=True, help="JSON report")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    paths = {system: getattr(args, system) for system in SYSTEMS}
    try:
        groups = {system: load_groups(path) for system, path in paths.items()}
        cartoons = load_cartoons(args.data_dir, args.split)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    numbers = groups["base"].keys()
    for system in ("sft", "gan"):
        candidate = groups[system].keys()
        if candidate != numbers:
            parser.error(
                f"{system} contest IDs differ from base (missing {sorted(numbers - candidate)}, "
                f"extra {sorted(candidate - numbers)})"
            )
    if numbers - cartoons.keys():
        parser.error(f"contest IDs outside {args.split}: {sorted(numbers - cartoons.keys())}")

    judge = Judge(args.judge)
    summary = {
        f"{first}_vs_{second}": {"first_wins": 0, "second_wins": 0, "ties": 0}
        for first, second in PAIRS
    }
    results = []
    for number in sorted(numbers):
        captions = {system: by_number[number] for system, by_number in groups.items()}
        count = min(map(len, captions.values()))
        comparisons = {}
        for first, second in PAIRS:
            a, b = captions[first][:count], captions[second][:count]
            ab = judge(cartoons[number], a, b)
            ba = judge(cartoons[number], b, a)
            margin = (ab - ba) / 2
            pair = f"{first}_vs_{second}"
            comparisons[pair] = {"ab": ab, "ba": ba, "margin": margin}
            outcome = "ties" if margin == 0 else "first_wins" if margin > 0 else "second_wins"
            summary[pair][outcome] += 1
        results.append({"contest_number": number, "captions_per_group": count, "comparisons": comparisons})

    for counts in summary.values():
        counts["first_win_rate"] = (counts["first_wins"] + counts["ties"] / 2) / len(results)
    report = {
        "judge": args.judge,
        "split": args.split,
        "inputs": {system: str(path) for system, path in paths.items()},
        "summary": summary,
        "contests": results,
    }
    with args.out.open("x", encoding="utf-8") as out:
        print(json.dumps(report, indent=2), file=out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
