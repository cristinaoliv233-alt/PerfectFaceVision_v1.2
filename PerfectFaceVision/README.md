# PerfectFaceVision v1.2 — Performance & Intelligence

## Features
- MediaPipe LIVE_STREAM asynchronous inference
- 640x480 inference with original-resolution display
- Multi-face temporary tracking IDs
- Face mesh / points / box view modes
- Head-orientation indicator (not an attention detector)
- Blendshape signals: smile and eye-blink/closed-eye signal
- CSV event log and user-triggered screenshot + JSON metadata
- Local webcam processing

## Install (Windows, Python 3.11)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Download `face_landmarker.task` into `models/`.

## Run
```powershell
python main.py
```

## Controls
- Q: quit
- M: cycle mesh / points / box
- S: save a screenshot and JSON metadata
- R: reset temporary tracking IDs

## Output
- `logs/events.csv`: timestamps and event metadata, no face images
- `captures/`: only screenshots explicitly requested with S, plus JSON metadata

## Important limitations
Face IDs are temporary visual tracking labels, not identity recognition.
The head-direction status estimates head orientation, not attention or eye gaze.
Blendshape values are geometric model outputs, not reliable emotion or fatigue diagnoses.
30+ FPS is a target, not guaranteed; actual speed depends on camera, CPU/GPU and lighting.
Do not capture or enroll other people without their informed permission.
