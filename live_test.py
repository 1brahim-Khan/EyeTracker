from pathlib import Path
import argparse, csv, json, time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import numpy as np
import pygame
import torch
from torch import nn
from gaze_features import extract_features, FEATURE_NAMES

ROOT = Path(__file__).resolve().parent

def load_model():
    ck = torch.load(ROOT / 'gaze_mlp.pt', map_location='cpu', weights_only=True)
    if list(ck['feature_names']) != list(FEATURE_NAMES):
        raise ValueError('Feature order does not match checkpoint.')
    model = nn.Sequential(nn.Linear(20,128),nn.ReLU(),nn.Dropout(.10),
        nn.Linear(128,64),nn.ReLU(),nn.Dropout(.10),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,2),nn.Sigmoid())
    model.load_state_dict(ck['state_dict']); model.eval()
    mean = np.asarray(ck['feature_mean'], dtype=np.float32)
    scale = np.asarray(ck['feature_scale'], dtype=np.float32)
    return model, mean, scale

def fit_calibration(raw, targets):
    # Ridge-regularized affine correction, centered at identity.
    A = np.column_stack([raw, np.ones(len(raw))])
    prior = np.array([[1.,0.],[0.,1.],[0.,0.]])
    penalty = np.diag([.02,.02,.002])
    return np.linalg.solve(A.T@A + penalty, A.T@targets + penalty@prior)

def correct(p, matrix):
    return np.clip(np.r_[p,1.] @ matrix, 0, 1)

def run(camera):
    model, mean, scale = load_model()
    torch.set_num_threads(1)
    options = vision.FaceLandmarkerOptions(base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT/'face_landmarker.task')), running_mode=vision.RunningMode.IMAGE, num_faces=1, output_facial_transformation_matrixes=True)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        cap.release(); raise RuntimeError('Unable to open webcam. Close other camera apps or try --camera 1.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    pygame.init()
    screen = pygame.display.set_mode((0,0),pygame.FULLSCREEN)
    w,h = screen.get_size(); font=pygame.font.SysFont(None,30); small=pygame.font.SysFont(None,23)
    clock=pygame.time.Clock(); pygame.mouse.set_visible(False)
    rng=np.random.default_rng(42)
    cal=np.array([(x,y) for y in (.1,.5,.9) for x in (.1,.5,.9)])
    cal=cal[rng.permutation(len(cal))]
    test=np.array([(x,y) for y in (.22,.40,.65,.78) for x in (.22,.40,.65,.78)])
    test=test[rng.permutation(len(test))[:12]]
    rows=[]; cal_raw=[]; cal_targets=[]; matrix=None; phase='intro'; i=0; start=0.; samples=[]; attempts=0; smoothed=None; prev=None; running=True
    def xy(p): return (int(p[0]*(w-1)), int(p[1]*(h-1)))
    def text(s,y, f=font): screen.blit(f.render(s,True,(230,230,230)),(18,y))
    try:
        with vision.FaceLandmarker.create_from_options(options) as detector:
            while running:
                for event in pygame.event.get():
                    if event.type==pygame.QUIT or (event.type==pygame.KEYDOWN and event.key==pygame.K_ESCAPE): running=False
                    if event.type==pygame.KEYDOWN and event.key==pygame.K_SPACE:
                        if phase=='intro': phase='cal'; i=0; start=time.monotonic(); samples=[]; attempts=0
                        elif phase=='test_intro': phase='test'; i=0; start=time.monotonic(); samples=[]; attempts=0
                        elif phase=='done': phase='free'; smoothed=None
                if not running: break
                ok, frame = cap.read(); p=None
                if ok:
                    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                    result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb)))
                    feat=extract_features(result,rgb.shape[1],rgb.shape[0])
                    if feat is not None:
                        with torch.inference_mode(): p=model(torch.from_numpy(((feat-mean)/scale).astype(np.float32))[None]).numpy()[0]
                        if not np.isfinite(p).all(): p=None
                screen.fill((18,22,29)); now=time.monotonic()
                if phase in ('cal','test'):
                    target=(cal if phase=='cal' else test)[i]
                    elapsed=now-start
                    pygame.draw.circle(screen,(250,215,80),xy(target),11)
                    pygame.draw.circle(screen,(255,255,255),xy(target),3)
                    text(f'{phase.upper()} {i+1}/{len(cal if phase=="cal" else test)} | Look at the dot | Esc to quit',12,small)
                    if p is None: text('Face not detected',38,small)
                    if .8 <= elapsed < 2.2 and p is not None: samples.append(p.copy())
                    if elapsed>=2.2:
                        if len(samples)<8:
                            attempts+=1
                            if attempts>=5: raise RuntimeError('Too few valid webcam frames. Check lighting, face visibility and camera speed, then retry.')
                            start=now; samples=[]
                        else:
                            raw=np.median(samples,axis=0)
                            if phase=='cal': cal_raw.append(raw); cal_targets.append(target.copy())
                            else:
                                cp=correct(raw,matrix)
                                rows.append(dict(target_x=float(target[0]),target_y=float(target[1]),raw_x=float(raw[0]),raw_y=float(raw[1]),calibrated_x=float(cp[0]),calibrated_y=float(cp[1]),valid_frames=len(samples),raw_error_px=float(np.linalg.norm((raw-target)*[w-1,h-1])),calibrated_error_px=float(np.linalg.norm((cp-target)*[w-1,h-1]))))
                            i+=1; start=now; samples=[]; attempts=0
                            if phase=='cal' and i==len(cal):
                                matrix=fit_calibration(np.asarray(cal_raw),np.asarray(cal_targets)); phase='test_intro'
                            elif phase=='test' and i==len(test):
                                raw_err=np.array([r['raw_error_px'] for r in rows]); corr_err=np.array([r['calibrated_error_px'] for r in rows])
                                summary={'screen_width':w,'screen_height':h,'test_targets':len(rows),'raw_mean_px':float(raw_err.mean()),'calibrated_mean_px':float(corr_err.mean()),'raw_median_px':float(np.median(raw_err)),'calibrated_median_px':float(np.median(corr_err)),'raw_mean_1080p_px':float(np.mean([np.linalg.norm([(r['raw_x']-r['target_x'])*1919,(r['raw_y']-r['target_y'])*1079]) for r in rows])),'calibrated_mean_1080p_px':float(np.mean([np.linalg.norm([(r['calibrated_x']-r['target_x'])*1919,(r['calibrated_y']-r['target_y'])*1079]) for r in rows]))}
                                with (ROOT/'live_test.csv').open('w',newline='') as f:
                                    writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
                                (ROOT/'live_metrics.json').write_text(json.dumps(summary,indent=2))
                                (ROOT/'calibration.json').write_text(json.dumps({'matrix':matrix.tolist(),'screen_size':[w,h]},indent=2))
                                print(json.dumps(summary,indent=2)); phase='done'
                elif phase=='intro':
                    text('Webcam gaze test: sit normally and keep your face visible.',20)
                    text('Press SPACE to begin 9-point calibration. ESC quits.',60)
                    text('Look only at the yellow targets. Do not move the mouse.',100)
                    text('Face detected' if p is not None else 'No face detected: check camera and lighting.',140)
                elif phase=='test_intro':
                    text('Calibration collected. Next: 12 different test targets.',20)
                    text('Press SPACE to begin. Predictions are hidden during testing.',60)
                elif phase=='done':
                    text(f'Raw mean error: {summary["raw_mean_px"]:.1f} px',20)
                    text(f'Calibrated mean error: {summary["calibrated_mean_px"]:.1f} px',60)
                    text('Results saved. Press SPACE for live preview or ESC to quit.',100)
                elif phase=='free':
                    text('Live preview: red = raw, green = calibrated and smoothed | ESC quits',12,small)
                    if p is not None:
                        cp=correct(p,matrix); smoothed=cp if smoothed is None else .25*cp+.75*smoothed
                        pygame.draw.circle(screen,(240,80,80),xy(p),10,2); pygame.draw.circle(screen,(80,240,130),xy(smoothed),13,3)
                    else: smoothed=None; text('Face not detected',40)
                pygame.display.flip(); clock.tick(30)
    finally:
        cap.release(); pygame.mouse.set_visible(True); pygame.quit()

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--camera',type=int,default=0); args=parser.parse_args(); run(args.camera)
