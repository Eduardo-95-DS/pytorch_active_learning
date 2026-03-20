#!/usr/bin/env python
"""
Auto-labeler for pytorch_active_learning.
Mode 1 (--prep): Pre-fills training_data/ from unlabeled_data/ using Claude API.
Mode 2 (--run):  Runs active_learning_basics.py and auto-answers annotation prompts.
"""

import os
import csv
import glob
import sys
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

UNLABELED_DIR = "unlabeled_data"
TRAINING_DIR = "training_data"
NEEDED = 305


def is_disaster(headline: str) -> str:
    """Returns '1' if disaster-related, '0' otherwise."""
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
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
    return "1" if result == "1" else "0"


# ─── MODE 1: Pre-fill training data ───────────────────────────────────────────

def load_already_labeled() -> set:
    labeled_ids = set()
    for filepath in glob.glob(os.path.join(TRAINING_DIR, "*.csv")):
        with open(filepath, "r") as f:
            for row in csv.reader(f):
                if row:
                    labeled_ids.add(row[0])
    return labeled_ids


def get_unlabeled_headlines() -> list:
    headlines = []
    for filepath in glob.glob(os.path.join(UNLABELED_DIR, "*.csv")):
        with open(filepath, "r") as f:
            for row in csv.reader(f):
                if row and len(row) >= 2:
                    headlines.append((row[0], row[1]))
    return headlines


def prep_training_data():
    """Pre-fills related.csv and not_related.csv in training_data/."""
    os.makedirs(TRAINING_DIR, exist_ok=True)

    already_labeled = load_already_labeled()
    unlabeled = get_unlabeled_headlines()

    to_label = [(id_, h) for id_, h in unlabeled if id_ not in already_labeled]
    to_label = to_label[:NEEDED]

    print(f"Labeling {len(to_label)} headlines for training data...")

    related_path = os.path.join(TRAINING_DIR, "related.csv")
    not_related_path = os.path.join(TRAINING_DIR, "not_related.csv")

    with open(related_path, "a", newline="") as rf, \
         open(not_related_path, "a", newline="") as nrf:
        rw = csv.writer(rf)
        nrw = csv.writer(nrf)

        for i, (id_, headline) in enumerate(to_label):
            label = is_disaster(headline)
            row = [id_, headline, label, "random", 0]
            if label == "1":
                rw.writerow(row)
                rf.flush()
            else:
                nrw.writerow(row)
                nrf.flush()
            print(f"[{i+1}/{len(to_label)}] ({label}) {headline}")

    print(f"\nDone. Labels written to {related_path} and {not_related_path}")


# ─── MODE 2: Run active_learning_basics.py and auto-answer prompts ────────────

def run_with_auto_annotation():
    """Spawns active_learning_basics.py and answers annotation prompts via Claude."""
    import pexpect

    print("Starting active_learning_basics.py with auto-annotation...\n")

    child = pexpect.spawn(
        "python active_learning_basics.py",
        encoding="utf-8",
        timeout=300  # 5 min timeout per prompt (training can be slow)
    )
    child.logfile = sys.stdout  # print everything to terminal

    while True:
        try:
            # Wait for the input prompt
            child.expect(r"> ")

            # Extract the last output before the prompt to get the headline
            before = child.before  # text printed before "> "

            # The headline is the last non-empty line before the prompt
            lines = [l.strip() for l in before.strip().splitlines() if l.strip()]

            # Filter out instruction lines to isolate the headline
            instruction_phrases = [
                "Please type 1",
                "Type 2",
                "or hit Enter",
                "type d",
                "type s",
                "All done",
                "Epoch:",
                "Sampling",
                "Retraining",
                "fscore",
                "auc",
                "Model saved",
            ]
            headline_lines = [
                l for l in lines
                if not any(phrase in l for phrase in instruction_phrases)
            ]

            if headline_lines:
                headline = headline_lines[-1]
                label = is_disaster(headline)
                print(f"\n[AUTO] ({label}) {headline}")
                child.sendline(label if label == "1" else "")
            else:
                # No headline found — just hit enter to continue
                child.sendline("")

        except pexpect.EOF:
            print("\nProcess finished.")
            break
        except pexpect.TIMEOUT:
            print("\nTimeout waiting for prompt — sending Enter.")
            child.sendline("")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "--run"

    if mode == "--prep":
        prep_training_data()
    elif mode == "--run":
        run_with_auto_annotation()
    else:
        print("Usage:")
        print("  python auto_label.py --prep   # pre-fill training data")
        print("  python auto_label.py --run    # auto-annotate active learning prompts")
