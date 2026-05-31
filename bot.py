import csv
import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


CSV_FILE = Path("reference/tickets.csv")
DATA_DIR = Path("data")
TRAIN_FILE = DATA_DIR / "train.jsonl"
VALID_FILE = DATA_DIR / "valid.jsonl"
LABELS_FILE = DATA_DIR / "labels.json"
STATS_FILE = DATA_DIR / "stats.json"

SEED = 42
VALID_RATIO = 0.1
MIN_CLASS_SAMPLES = 3
MAX_TRAIN_PER_CLASS = 800

SYSTEM_PROMPT = (
    "Ты AI-маршрутизатор Service Desk.\n"
    "Определи рабочую группу для обращения.\n"
    "Верни только точное название рабочей группы. Без пояснений."
)


def clean_text(value: str) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_user_message(row: dict) -> str:
    topic = clean_text(row.get("Тема обращения", ""))
    description = clean_text(row.get("Описание", ""))

    parts = []
    if topic:
        parts.append(f"Тема: {topic}")
    if description:
        parts.append(f"Описание: {description}")

    return "\n".join(parts)


def make_sample(user_message: str, workgroup: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": workgroup},
        ]
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    random.seed(SEED)
    DATA_DIR.mkdir(exist_ok=True)

    grouped = defaultdict(list)
    total_rows = 0
    skipped_empty = 0

    with CSV_FILE.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            total_rows += 1
            user_message = build_user_message(row)
            workgroup = clean_text(row.get("Рабочая группа", ""))

            if not user_message or not workgroup:
                skipped_empty += 1
                continue

            grouped[workgroup].append(make_sample(user_message, workgroup))

    class_counts = Counter({label: len(items) for label, items in grouped.items()})
    rare_labels = sorted(
        [label for label, count in class_counts.items() if count < MIN_CLASS_SAMPLES]
    )

    train_data = []
    valid_data = []

    for label, items in grouped.items():
        if label in rare_labels:
            continue

        random.shuffle(items)

        n_train = min(
            len(items) - 1,
            MAX_TRAIN_PER_CLASS if MAX_TRAIN_PER_CLASS else len(items) - 1,
        )
        n_valid = max(1, round(n_train * VALID_RATIO / (1 - VALID_RATIO)))
        n_valid = min(n_valid, len(items) - n_train)

        train_part = items[:n_train]
        valid_part = items[n_train : n_train + n_valid]

        valid_data.extend(valid_part)
        train_data.extend(train_part)

    random.shuffle(train_data)
    random.shuffle(valid_data)

    write_jsonl(TRAIN_FILE, train_data)
    write_jsonl(VALID_FILE, valid_data)

    train_counts = Counter(item["messages"][-1]["content"] for item in train_data)
    valid_counts = Counter(item["messages"][-1]["content"] for item in valid_data)
    labels = [
        {"label": label, "train": train_counts[label], "valid": valid_counts[label]}
        for label in sorted(train_counts)
    ]

    LABELS_FILE.write_text(
        json.dumps(labels, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    stats = {
        "source": str(CSV_FILE),
        "total_csv_rows": total_rows,
        "skipped_empty_rows": skipped_empty,
        "min_class_samples": MIN_CLASS_SAMPLES,
        "max_train_per_class": MAX_TRAIN_PER_CLASS,
        "valid_ratio": VALID_RATIO,
        "classes_total": len(class_counts),
        "classes_used": len(labels),
        "classes_skipped_rare": len(rare_labels),
        "train_samples": len(train_data),
        "valid_samples": len(valid_data),
        "rare_labels": [
            {"label": label, "count": class_counts[label]} for label in rare_labels
        ],
    }
    STATS_FILE.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved {len(train_data)} train samples to {TRAIN_FILE}")
    print(f"Saved {len(valid_data)} valid samples to {VALID_FILE}")
    print(f"Used {len(labels)} classes, skipped {len(rare_labels)} rare classes")
    print("Top train classes:")
    for label, count in train_counts.most_common(10):
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
