# EyeTracker

EyeTracker estimates where you're looking on the screen using a webcam. It runs locally, leaves the system cursor alone, and saves measurements without recording webcam images.

## Run on Windows

Install 64-bit Python 3.12 and connect a webcam. In PowerShell, run:

```powershell
git clone https://github.com/1brahim-Khan/EyeTracker.git
cd EyeTracker
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe live_test.py
```

Both model files are included. For the longer V2 test, run `.\.venv\Scripts\python.exe live_test_v2.py`. If the default webcam fails, close other camera apps, check Windows camera permissions, or add `--camera 1` to the command.

## Controls and results

- Wait for **Face detected**, press **Space**, and look at each yellow dot until it disappears. Press **Space** at each stage prompt. **Esc** exits.
- The quick test uses 9 calibration targets and 12 test targets. V2 uses 25 calibration targets, 12 validation targets to select a calibration method, and 12 final test targets.
- After testing, press **Space** for the preview. Red shows the raw estimate. Green shows the calibrated, smoothed estimate.
- The scripts save calibration and metrics JSON files and a per-target CSV next to the scripts. V2 also saves derived face and eye features in `v2_personal_data.npz`. Later runs can overwrite these files. Git ignores all generated session files.

Reported errors measure the distance from each dot to the median gaze estimate while you look at it. Recalibrate after changing your webcam or screen position.
