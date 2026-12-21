#!/usr/bin/env python3
"""Pretend to be a dictation app, for testing live mode.

Type a question and press Enter: it is written into the questions file a few
words at a time, at speaking speed, the way a dictation app writes as you talk.
Run live mode in another terminal to watch the coach pick it up.

    python3 dictate.py                 # writes to questions.txt next to this script
    python3 dictate.py --wpm 200       # faster speaker
    python3 dictate.py --file other.txt
"""
import argparse
import os
import random
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def speak_into(path, text, wpm):
    words = text.split()
    delay = 60.0 / wpm
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n")
        for i, w in enumerate(words):
            f.write(("" if i == 0 else " ") + w)
            f.flush()
            os.fsync(f.fileno())
            print(w, end=" ", flush=True)
            # dictation apps write in small bursts, with a natural jitter
            time.sleep(delay * random.uniform(0.6, 1.4))
    print()


def main():
    ap = argparse.ArgumentParser(description="Simulate a dictation app writing into a file.")
    ap.add_argument("--file", default=os.path.join(HERE, "questions.txt"))
    ap.add_argument("--wpm", type=int, default=150, help="speaking speed in words per minute")
    args = ap.parse_args()
    path = os.path.abspath(args.file)
    print(f"Writing into {path} at {args.wpm} words/min.")
    print("Type a question and press Enter. Ctrl-C or an empty line twice to quit.\n")
    empty = 0
    try:
        while True:
            text = input("You: ").strip()
            if not text:
                empty += 1
                if empty >= 2:
                    break
                continue
            empty = 0
            speak_into(path, text, args.wpm)
    except (KeyboardInterrupt, EOFError):
        pass
    print("\nDone.")


if __name__ == "__main__":
    main()
