import json
from collections import Counter
from pathlib import Path


DATA_DIR = Path("data")
TRAIN_FILE = DATA_DIR / "train.jsonl"
VALID_FILE = DATA_DIR / "valid.jsonl"


def load_labels(path: Path) -> Counter:
    counts = Counter()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            counts[item["messages"][-1]["content"]] += 1
    return counts


def print_distribution(name: str, counts: Counter) -> None:
    print(f"\n{name}: {sum(counts.values())} samples, {len(counts)} classes")
    print("Самые частые классы:")
    for label, count in counts.most_common(15):
        print(f"  {label}: {count}")

    rare = [(label, count) for label, count in counts.items() if count < 5]
    if rare:
        print(
            f"Диагностика: классов с количеством примеров меньше 5: {len(rare)}"
        )


def main() -> None:
    train_counts = load_labels(TRAIN_FILE)
    valid_counts = load_labels(VALID_FILE)

    print_distribution("train", train_counts)
    print_distribution("valid", valid_counts)

    missing_in_valid = sorted(set(train_counts) - set(valid_counts))
    if missing_in_valid:
        print("\nКлассы, которых нет в valid:")
        for label in missing_in_valid:
            print(f"  {label}")


if __name__ == "__main__":
    main()
