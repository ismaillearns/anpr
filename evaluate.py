"""Measure reading accuracy on the 150 real test plates of P-LPCD.

    python evaluate.py --images <test images folder> --labels <test labels folder> \
                       --data <dataset yaml with class names>
"""
import argparse
import csv
from pathlib import Path

import cv2

from anpr import ANPR, clean_text, join_pieces


def edit_distance(a, b):
    """Number of character mistakes between two strings."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1,
                                           previous + (x != y))
    return row[-1]


def true_text(label_file, names, width, height):
    """Build the correct plate number from the character boxes."""
    pieces = []
    for line in label_file.read_text().splitlines():
        cls, x, y, _, h = line.split()[:5]
        pieces.append((float(x) * width, float(y) * height,
                       float(h) * height, names[int(cls)]))
    return clean_text(join_pieces(pieces))


def main():
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    names = yaml.safe_load(Path(args.data).read_text())["names"]
    system = ANPR()
    total = correct = mistakes = characters = 0
    failures = []

    for path in sorted(Path(args.images).iterdir()):
        label = Path(args.labels) / (path.stem + ".txt")
        image = cv2.imread(str(path))
        if image is None or not label.exists():
            continue
        truth = true_text(label, names, image.shape[1], image.shape[0])
        if not truth:
            continue
        # P-LPCD images are already cropped plates, so read them directly
        guess = system.read_plate(image) or ""
        total += 1
        characters += len(truth)
        mistakes += min(edit_distance(truth, guess), len(truth))
        if guess == truth:
            correct += 1
        else:
            failures.append([path.name, truth, guess])

    if total == 0:
        raise SystemExit("No labelled images found. Check the folder paths.")
    print("Reader:", "YOLO characters" if system.char_model else "EasyOCR")
    print(f"Plates tested:      {total}")
    print(f"Exact plate match:  {correct / total:.1%}  (target: 80%)")
    print(f"Character accuracy: {1 - mistakes / characters:.1%}")
    with open("failures.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "correct", "predicted"])
        writer.writerows(failures)
    print("Wrong reads saved to failures.csv")


if __name__ == "__main__":
    main()
