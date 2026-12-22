"""Web app:  streamlit run app.py"""
import tempfile
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from anpr import ANPR, clean_text, draw, load_whitelist, new_record

st.set_page_config(page_title="Pakistani ANPR", page_icon="🚗")
st.title("🚗 Pakistani Number Plate Recognition")


@st.cache_resource(show_spinner="Loading models...")
def load_system():
    return ANPR()


system = load_system()
if system.detector is None:
    st.info("Plate detector not trained yet: upload close-up photos of a plate only.")

# The log is kept per visitor, so people do not see each other's plates
st.session_state.setdefault("log", [])

text = st.sidebar.text_area("Registered plates (one per line)",
                            "\n".join(sorted(load_whitelist())))
whitelist = {clean_text(line) for line in text.splitlines() if line.strip()}


def record_plate(plate):
    record = new_record(plate, whitelist)
    st.session_state.log.append(record)
    if record["status"] == "AUTHORIZED":
        st.success(f"{plate}: AUTHORIZED, open the gate")
    else:
        st.error(f"{plate}: UNAUTHORIZED")


def handle_image(file):
    data = np.frombuffer(file.getvalue(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not open this image.")
        return
    results = system.process(image)
    for plate, box in results:
        draw(image, box, plate, whitelist)
    st.image(image, channels="BGR")
    if not results:
        st.warning("No number plate found.")
    for plate, _ in results:
        if plate:
            record_plate(plate)
        else:
            st.warning("Plate found but could not be read.")


def handle_video(file):
    with tempfile.NamedTemporaryFile(suffix=".mp4") as temp:
        temp.write(file.getvalue())
        temp.flush()
        video = cv2.VideoCapture(temp.name)
        screen, seen, number = st.empty(), Counter(), 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if number % 10 == 0:  # every 10th frame keeps it fast
                for plate, box in system.process(frame):
                    draw(frame, box, plate, whitelist)
                    if plate:
                        seen[plate] += 1
                        if seen[plate] == 2:  # confirmed by 2 frames
                            record_plate(plate)
                screen.image(frame, channels="BGR")
            number += 1
        video.release()
    if not any(count >= 2 for count in seen.values()):
        st.warning("No plate could be confirmed in this video.")


photo_tab, camera_tab, video_tab = st.tabs(["Photo", "Camera", "Video"])

with photo_tab:
    file = st.file_uploader("Upload a car photo", type=["jpg", "jpeg", "png"])
    if file and st.button("Read plate"):
        handle_image(file)

with camera_tab:
    if st.toggle("Turn camera on"):
        shot = st.camera_input("Take a picture of a number plate")
        if shot and st.button("Read snapshot"):
            handle_image(shot)

with video_tab:
    clip = st.file_uploader("Upload a short video", type=["mp4", "avi", "mov"])
    if clip and st.button("Process video"):
        handle_video(clip)

st.subheader("Entry log")
if st.session_state.log:
    table = pd.DataFrame(st.session_state.log)
    st.dataframe(table, hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False), "log.csv")
else:
    st.write("No entries yet.")
