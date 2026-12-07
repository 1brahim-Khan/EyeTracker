# EyeTracker

EyeTracker estimates where you're looking on the screen using a webcam. It runs locally, leaves the system cursor alone, and can translate a deliberate blink into a left click. Webcam images stay on the device.

## Run on Windows

Install 64-bit Python 3.12 and connect a webcam. In PowerShell, run:

```powershell
git clone https://github.com/1brahim-Khan/EyeTracker.git
cd EyeTracker
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe eye_tracker.py
```


Both model files are included. If the default webcam fails, close other camera apps, check Windows camera permissions, or add `--camera 1` to the command.

## Live preview and blink click

- The preview starts as soon as your face is visible. It shows the smoothed output of the bundled gaze model and leaves the mouse pointer where it is.
- Select **Calibrate eyes** or press **C**. Look straight ahead with your eyes open for about two seconds. This sets an open-eye baseline for blink detection.
- Select **Enable clicking** or press **B**. Position the mouse pointer where you want to click, close both eyes for about half a second, then reopen them. This sends one left click at the pointer's current location, including over other Windows apps.
- Press **B** in EyeTracker to disable clicking, **C** to recalibrate, or **Esc** to quit. Clicking starts off each time you launch the app.

The preview uses the original model because it had the lowest final-test error in the supplied V2 session. The short setup calibrates blink detection only.

## Benchmark scripts

Run `.\.venv\Scripts\python.exe live_test.py` for the original 9-target calibration and 12-target test, or use `live_test_v2.py` for the longer comparison. Press **Space** at each prompt and **Esc** to quit. These scripts save calibration, metrics and test data locally. Git ignores the generated session files.
