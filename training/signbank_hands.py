"""
Real hand tracking of real signs, for the tests of the personal recognizer.

Runs MediaPipe Hands on the ASL Signbank clips of public/models/signs and
keeps every hand it finds in every frame (its 21 points, and the left/right
label with its confidence), exactly as a webcam would give them to the app,
flickering labels and lost frames included. A sample of the clips is packed
into a small binary file used by src/core/learn/realhands.test.ts.

    pip install mediapipe==0.10.18 opencv-python-headless "numpy<2"
    python training/signbank_hands.py public/models/signs src/core/learn/testdata

File format (signbank_hands.bin, 16-bit integers, little endian), per frame:
    number of hands, then for each hand: side (0 = Left, 1 = Right),
    confidence x 1000, then x, y, z of 21 points x 10000.
signbank_hands.json lists the clips: name, fps, aspect ratio, frame count
and offset (in integers) of the first frame.

The landmarks come from ASL Signbank videos (CC BY-NC-SA 4.0), see
public/models/signs/LICENSE.txt; this derived data has the same license.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import mediapipe as mp
import numpy as np

SRC, DST = sys.argv[1], sys.argv[2]
# One clip in EVERY is kept: about 160 of the 1,413 clips.
EVERY = 9


def track(name):
    """Hands found in every frame of one clip."""
    cap = cv2.VideoCapture(os.path.join(SRC, name))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    aspect = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    frames = []
    with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            found = []
            for points, handedness in zip(result.multi_hand_landmarks or [], result.multi_handedness or []):
                label = handedness.classification[0]
                coords = [v for q in points.landmark for v in (q.x, q.y, q.z)]
                found.append((label.label, label.score, coords))
            frames.append(found)
    return {'name': name[:-4], 'fps': fps, 'aspect': aspect, 'frames': frames}


def main():
    names = sorted((n for n in os.listdir(SRC) if n.endswith('.mp4')), key=lambda n: int(n[:-4]))[::EVERY]
    with ProcessPoolExecutor(2) as pool:
        clips = [c for c in pool.map(track, names) if sum(1 for f in c['frames'] if f) >= 10]
    data, index = [], []
    for clip in clips:
        index.append({'name': clip['name'], 'fps': round(clip['fps'], 3), 'aspect': round(clip['aspect'], 4),
                      'frames': len(clip['frames']), 'offset': len(data)})
        for found in clip['frames']:
            data.append(len(found))
            for side, score, coords in found:
                data += [1 if side == 'Right' else 0, round(score * 1000)]
                data += [int(round(v * 10000)) for v in coords]
    os.makedirs(DST, exist_ok=True)
    np.asarray(data, dtype='<i2').tofile(os.path.join(DST, 'signbank_hands.bin'))
    with open(os.path.join(DST, 'signbank_hands.json'), 'w') as f:
        json.dump({'scale': 10000, 'clips': index}, f)
    print(f'{len(clips)} clips, {len(data) * 2 / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
