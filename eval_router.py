import argparse
import json
from collections import Counter, defaultdict

from mlx_lm import generate, load


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER_PATH = "router_adapters_1_5b"

SYSTEM_PROMPT = (
    "Ты AI-маршрутизатор Service Desk.\n"
    "Определи рабочую группу для обращения.\n"
    "Верни только точное название рабочей группы. Без пояснений."
)


def extract_example(line: str):
    item = json.loads(line)

    user_text = ""
    expected = ""

    for msg in item["messages"]:
        if msg["role"] == "user":
            user_text = msg["content"]
        elif msg["role"] == "assistant":
            expected = msg["content"].strip()

    return user_text, expected


def build_prompt(user_text: str, tokenizer) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-path", default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--valid", default="data/valid.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    model, tokenizer = load(args.model, adapter_path=args.adapter_path)

    total = 0
    correct = 0

    expected_counter = Counter()
    predicted_counter = Counter()
    errors_by_expected = Counter()
    confusion = defaultdict(Counter)

    with open(args.valid, "r", encoding="utf-8") as f:
        for line in f:
            if args.limit and total >= args.limit:
                break

            user_text, expected = extract_example(line)

            prompt = build_prompt(user_text, tokenizer)

            predicted = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=32,
                verbose=False,
            ).strip()

            total += 1
            expected_counter[expected] += 1
            predicted_counter[predicted] += 1

            is_correct = predicted == expected

            if is_correct:
                correct += 1
            else:
                errors_by_expected[expected] += 1
                confusion[expected][predicted] += 1

                print("=" * 80)
                print(f"TEXT      : {user_text}")
                print(f"EXPECTED  : {expected}")
                print(f"PREDICTED : {predicted}")

    accuracy = correct / total if total else 0

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total    : {total}")
    print(f"Correct  : {correct}")
    print(f"Accuracy : {accuracy:.2%}")

    print("\nTOP PREDICTED GROUPS")
    print("=" * 80)
    for group, count in predicted_counter.most_common(20):
        print(f"{group}: {count}")

    print("\nERRORS BY EXPECTED GROUP")
    print("=" * 80)
    for group, count in errors_by_expected.most_common(20):
        print(f"{group}: {count} / {expected_counter[group]}")

    print("\nCONFUSION")
    print("=" * 80)
    for expected, preds in confusion.items():
        most_common = preds.most_common(5)
        formatted = ", ".join(f"{pred}={count}" for pred, count in most_common)
        print(f"{expected} -> {formatted}")


if __name__ == "__main__":
    main()