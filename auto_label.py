#!/usr/bin/env python
"""
Auto-labeler for pytorch_active_learning Chapter 2.
Reads headlines from unlabeled_data/, classifies them using Claude API,
and writes labeled output to training_data/.
"""

import os
import csv
import glob
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

UNLABELED_DIR = "unlabeled_data"
TRAINING_DIR = "training_data"
NEEDED = 305

def is_disaster(headline: str) -> int:
    """Returns 1 if disaster-related, 0 otherwise."""
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",  # fast + cheap for classification
        max_tokens=5,
        system=(
            "You are a binary text classifier. "
            "Classify news headlines as disaster-related (1) or not (0). "
            "Disaster-related means: natural disasters, accidents, disease outbreaks, "
            "wars, terrorist attacks, deaths, floods, fires, earthquakes, or any event "
            "causing significant harm or loss of life. "
            "Reply with ONLY the digit 1 or 0. No explanation."
        ),
        messages=[{"role": "user", "content": headline}]
    )
    result = response.content[0].text.strip()
    return 1 if result == "1" else 0

def load_already_labeled() -> set:
    """Returns set of IDs already in training_data/."""
    labeled_ids = set()
    for filepath in glob.glob(os.path.join(TRAINING_DIR, "*.csv")):
        with open(filepath, "r") as f:
            for row in csv.reader(f):
                if row:
                    labeled_ids.add(row[0])
    return labeled_ids

def get_unlabeled_headlines() -> list:
    """Returns list of (id, headline) from unlabeled_data/."""
    headlines = []
    for filepath in glob.glob(os.path.join(UNLABELED_DIR, "*.csv")):
        with open(filepath, "r") as f:
            for row in csv.reader(f):
                if row and len(row) >= 2:
                    headlines.append((row[0], row[1]))
    return headlines

def main():
    os.makedirs(TRAINING_DIR, exist_ok=True)
    output_path = os.path.join(TRAINING_DIR, "auto_labeled.csv")

    already_labeled = load_already_labeled()
    unlabeled = get_unlabeled_headlines()

    # Filter out already labeled
    to_label = [(id_, h) for id_, h in unlabeled if id_ not in already_labeled]
    to_label = to_label[:NEEDED]

    print(f"Labeling {len(to_label)} headlines...")

    with open(output_path, "a", newline="") as f:
        writer = csv.writer(f)
        for i, (id_, headline) in enumerate(to_label):
            label = is_disaster(headline)
            writer.writerow([id_, headline, label, "random", 0])
            f.flush()  # write immediately in case of interruption
            print(f"[{i+1}/{len(to_label)}] ({label}) {headline}")

    print(f"\nDone. Labels written to {output_path}")

if __name__ == "__main__":
    main()
