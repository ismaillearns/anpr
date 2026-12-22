"""Run on a laptop with a webcam or a video file.

    python live.py                  # webcam
    python live.py --source car.mp4 # video file
Press q to quit.
"""
import argparse
import time
from collections import Counter

import cv2

from anpr import ANPR, draw, load_whitelist, new_record, save_record

parser = argparse.ArgumentParser()
parser.add_argument("--source", default="0", help="0 = webcam, or a video path")
parser.add_argument("--every", type=int, default=5, help="analyse every Nth frame")
args = parser.parse_args()

system = ANPR()
whitelist = load_whitelist()
video = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
if not video.isOpened():
    raise SystemExit(f"Could not open {args.source}")

seen = Counter()    # how many times each plate was read
logged_at = {}      # plate -> time it was last logged
results = []
frames, start = 0, time.time()

while True:
    ok, frame = video.read()
    if not ok:
        break
    if frames % args.every == 0:
        results = system.process(frame)
        for plate, _ in results:
            if plate is None:
                continue
            seen[plate] += 1
            # Log only after 2 reads (avoids mistakes), once per minute
            if seen[plate] >= 2 and time.time() - logged_at.get(plate, 0) > 60:
                record = new_record(plate, whitelist)
                save_record(record)
                logged_at[plate] = time.time()
                print(record)
                if record["status"] == "UNAUTHORIZED":
                    print("\aALERT: unknown vehicle", plate)
    frames += 1

    for plate, box in results:
        draw(frame, box, plate, whitelist)
    fps = frames / (time.time() - start)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow("ANPR (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
print(f"Average FPS: {frames / (time.time() - start):.1f}")
