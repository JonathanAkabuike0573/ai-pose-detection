# AI Pose Detection

A real-time human pose detection and workout-tracking system built for **CENG260 – Smart Embedded Systems**. A webcam feeds live video into a MoveNet pose-estimation model running on a Google Coral Edge TPU accelerator attached to a Raspberry Pi, which tracks 17 body keypoints and counts exercise reps in real time.

**Team:** Kyle, Jonathan Akabuike, Nathan Cassar, Michael Prosa, Tariq May

## Demo

[Watch the demo video on YouTube](https://youtube.com/shorts/6QakjgiSpf8)

![Pose detection running live](assets/screenshot.png)

*Live bicep-curl counting: the skeleton overlay tracks all 17 keypoints while the shoulder-to-wrist distance drives the rep counter shown in the corner.*

## How it works

A frame is captured from the webcam, resized to the model's expected input, and run through the MoveNet Single Pose Lightning model (INT8-quantized, compiled for the Edge TPU) via `pycoral`. The model outputs 17 keypoints, each with an (x, y, confidence) triple. From there:

- **Bicep curl counting** — tracks the distance between the right shoulder and right wrist. Once that distance drops below a "curled" threshold and later rises above an "extended" threshold, one rep is counted. A simple two-state machine (`curl_up` / `curl_down`) prevents double-counting mid-rep.
- **Live overlay** — every keypoint is drawn on the frame along with its label, plus running FPS, current shoulder-to-wrist distance, and the rep count.

The version in this repo (`src/movenet_pose_estimation.py`) implements the core pose-estimation and bicep-curl counting loop. The project later grew into a "2.0" build, developed collaboratively by the full team, adding:

- Squat rep counting alongside bicep curls
- Voice commands ("switch to bicep", "switch to squat", "reset bicep", "reset squat") to control the app hands-free
- Output on a Raspberry Pi Sense HAT's 8x8 LED matrix, removing the need for a keyboard/monitor entirely

## Hardware

- Webcam
- Google Coral USB Accelerator (Edge TPU) — offloads MoveNet inference from the Pi's CPU, boosting both FPS and pose-tracking accuracy over running the model on-CPU
- Raspberry Pi
- Raspberry Pi Sense HAT (v2.0 — LED matrix output)

## Software

- Python
- OpenCV (`opencv-python`) — video capture and drawing
- `pycoral` / Edge TPU runtime — running the MoveNet model on the Coral accelerator
- Pillow — image resizing for model input
- Raspberry Pi OS, developed in Thonny and VS Code

## Project structure

```
ai-pose-detection/
├── src/
│   └── movenet_pose_estimation.py   # capture loop, pose inference, bicep-curl counter
├── models/
│   └── movenet_single_pose_lightning_ptq_edgetpu.tflite
├── assets/
│   ├── demo.mp4
│   └── screenshot.png
└── requirements.txt
```

## Running it

Requires a Coral Edge TPU accelerator connected to the host machine.

```bash
pip install -r requirements.txt
python src/movenet_pose_estimation.py
```

Press `q` to quit the live view.

## Challenges

- **Single-threaded execution** — capture, inference, and drawing all run on one thread, which could stall the video feed under load.
- **Sense HAT integration** — getting reliable output on the LED matrix took several iterations.
- **Squat-counter sensitivity** — tuning the distance thresholds so a squat registers reliably without over- or under-counting.
