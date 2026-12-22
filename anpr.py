"""Core of the ANPR system.

Pipeline:  image -> find plate -> crop -> read text -> fix format
           -> check whitelist -> write log
"""
import csv
import os
import re
from datetime import datetime, timedelta

import cv2

PLATE_MODEL = "models/plate_detector.pt"   # finds the plate (after training)
CHAR_MODEL = "models/char_reader.pt"       # reads characters (optional)
WHITELIST_FILE = "whitelist.csv"
LOG_FILE = "log.csv"

# Punjab format: 2-3 letters followed by 3-4 digits, e.g. LEA1234
PLATE_PATTERN = re.compile(r"^[A-Z]{2,3}\d{3,4}$")

# Characters that OCR often mixes up
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2",
            "A": "4", "S": "5", "G": "6", "B": "8"}

# Words printed on plates that are not part of the number
IGNORE_WORDS = {"PUNJAB", "ISLAMABAD", "ICT"}


# ---------- Text helpers ----------

def clean_text(text):
    """Upper-case and keep only letters and digits."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def fix_plate(text):
    """Return a valid plate number, or None if the text cannot be one."""
    text = clean_text(text)
    if PLATE_PATTERN.match(text):
        return text

    best, fewest_changes = None, 99
    for n in (3, 2):  # try 3 letters, then 2 letters
        letters = "".join(TO_LETTER.get(c, c) for c in text[:n])
        digits = "".join(TO_DIGIT.get(c, c) for c in text[n:])
        candidate = letters + digits
        changes = sum(a != b for a, b in zip(text, candidate))
        if PLATE_PATTERN.match(candidate) and changes < fewest_changes:
            best, fewest_changes = candidate, changes
    return best


def join_pieces(pieces):
    """Put text pieces in reading order (top line first, left to right).

    Each piece is (x_center, y_center, height, text).
    Small text (year, province name) is dropped.
    """
    pieces = [p for p in pieces if clean_text(p[3]) not in IGNORE_WORDS | {""}]
    if not pieces:
        return ""
    tallest = max(p[2] for p in pieces)
    pieces = [p for p in pieces if p[2] >= 0.5 * tallest]

    lines = []
    for piece in sorted(pieces, key=lambda p: p[1]):
        if lines and abs(piece[1] - lines[-1][-1][1]) < 0.5 * tallest:
            lines[-1].append(piece)   # same line
        else:
            lines.append([piece])     # new line
    return "".join(clean_text(p[3]) for line in lines for p in sorted(line))


# ---------- Models ----------

class ANPR:
    def __init__(self, plate_model=PLATE_MODEL, char_model=CHAR_MODEL):
        # Imported here so the helper functions can be tested without them
        from ultralytics import YOLO

        # Without a trained plate model, the whole photo is read (close-ups only)
        self.detector = None
        if os.path.exists(plate_model):
            self.detector = YOLO(plate_model)
        self.char_model = None
        self.ocr = None
        if os.path.exists(char_model):
            self.char_model = YOLO(char_model)
        else:
            import easyocr
            self.ocr = easyocr.Reader(["en"], gpu=False)

    def find_plates(self, image):
        """Return a list of plate boxes (x1, y1, x2, y2)."""
        if self.detector is None:
            height, width = image.shape[:2]
            return [(0, 0, width, height)]
        result = self.detector(image, conf=0.4, verbose=False)[0]
        return [tuple(map(int, box)) for box in result.boxes.xyxy.tolist()]

    def read_plate(self, crop):
        """Return the plate number in a cropped plate image, or None."""
        if self.char_model:
            return self._read_with_yolo(crop)
        return self._read_with_easyocr(crop)

    def _read_with_yolo(self, crop):
        result = self.char_model(crop, conf=0.4, agnostic_nms=True, verbose=False)[0]
        pieces = []
        for (x, y, _, h), cls in zip(result.boxes.xywh.tolist(),
                                     result.boxes.cls.tolist()):
            pieces.append((x, y, h, result.names[int(cls)]))
        return fix_plate(join_pieces(pieces))

    def _read_with_easyocr(self, crop):
        scale = min(3, 1200 / max(crop.shape[:2]))   # limit size to save memory
        big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 9, 50, 50)          # remove noise
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Try the raw crop first, then the thresholded one
        for image in (big, binary):
            pieces = []
            for points, text, _ in self.ocr.readtext(image):
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                pieces.append((sum(xs) / 4, sum(ys) / 4,
                               max(ys) - min(ys), text))
            plate = fix_plate(join_pieces(pieces))
            if plate:
                return plate
        return None

    def process(self, image):
        """Find and read every plate. Returns a list of (plate, box)."""
        found = []
        for x1, y1, x2, y2 in self.find_plates(image):
            crop = image[y1:y2, x1:x2]
            if crop.size:
                found.append((self.read_plate(crop), (x1, y1, x2, y2)))
        return found


# ---------- Gate access and logging ----------

def load_whitelist(path=WHITELIST_FILE):
    with open(path, newline="") as f:
        return {clean_text(row["plate"]) for row in csv.DictReader(f)}


def check_access(plate, whitelist):
    return "AUTHORIZED" if plate in whitelist else "UNAUTHORIZED"


def draw(image, box, plate, whitelist):
    """Draw a green box for allowed cars, red for others, yellow if unread."""
    if plate is None:
        color, label = (0, 255, 255), "unreadable"
    elif plate in whitelist:
        color, label = (0, 255, 0), f"{plate} AUTHORIZED"
    else:
        color, label = (0, 0, 255), f"{plate} UNAUTHORIZED"
    x1, y1, x2, y2 = box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, label, (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def new_record(plate, whitelist):
    return {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "plate": plate,
            "status": check_access(plate, whitelist)}


def save_record(record, path=LOG_FILE, keep_days=30):
    """Add a record to the CSV log and delete records older than keep_days."""
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    limit = (datetime.now() - timedelta(days=keep_days)).strftime("%Y-%m-%d %H:%M:%S")
    rows = [r for r in rows if r["timestamp"] >= limit] + [record]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "plate", "status"])
        writer.writeheader()
        writer.writerows(rows)
