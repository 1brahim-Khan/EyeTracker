# EyeTracker

EyeTracker estimates where you're looking on the screen using a webcam. It runs locally, can move the Windows pointer with your gaze and translate a deliberate blink into a left click. Webcam images stay on the device.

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

## Full-screen and background controls

- EyeTracker opens full screen. Press **F11** to switch window modes, **Tab** inside EyeTracker to minimize and use other apps, or **Esc** inside EyeTracker to quit.
- Press **F8** anywhere to toggle gaze movement of the real pointer on the primary monitor. Movement starts off and pauses when tracking is lost. Use **F8** to regain manual pointer control.
- Select **Calibrate eyes** or press **C** inside EyeTracker. Center your face in the mirrored preview and keep both eyes open. Setup takes about two seconds once enough usable eye samples arrive and times out after 15 seconds.
- Once calibrated, press **F9** from any Windows app to toggle blink clicking. Close both eyes for about half a second, then reopen them to left-click at the current pointer location. Clicking starts off.
- The live estimate uses the original gaze model with smoothing. The short setup calibrates blink detection only.

## Benchmark scripts

Run `.\.venv\Scripts\python.exe live_test.py` for the original 9-target calibration and 12-target test, or use `live_test_v2.py` for the longer comparison. Press **Space** at each prompt and **Esc** to quit. These scripts save calibration, metrics and test data locally. Git ignores the generated session files.
