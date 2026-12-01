"""V2: compare personal gaze calibrators with independent validation and test targets.
Place beside the original live_test.py and its model files. No OS mouse control.
"""
from pathlib import Path
import argparse, csv, json, time
import numpy as np

ROOT = Path(__file__).resolve().parent

# All fitting is at the target level: successive webcam frames are correlated.
def design(raw, features, spec):
    kind = spec['kind']
    p = np.atleast_2d(raw)
    if kind == 'offset':
        return np.ones((len(p), 1))
    if kind in ('diagonal', 'affine'):
        return np.column_stack([np.ones(len(p)), p - .5])
    f = np.atleast_2d(features)[:, spec['indices']]
    f = np.clip((f - np.asarray(spec['mean'])) / np.asarray(spec['scale']), -5, 5)
    return np.column_stack([np.ones(len(p)), p - .5, f])


def fit_candidate(raw, features, targets, kind, alpha=0., indices=None):
    spec = {'kind': kind, 'alpha': alpha}
    if kind == 'raw':
        return spec
    if indices is not None:
        f = features[:, indices]
        spec.update(indices=list(indices), mean=f.mean(0).tolist(),
                    scale=np.maximum(f.std(0), 1e-5).tolist())
    A = design(raw, features, spec)
    residual = targets - raw
    penalty = np.eye(A.shape[1]) * alpha
    penalty[0, 0] = .5  # modest shrinkage of intercept toward zero
    if kind == 'diagonal':
        beta = np.zeros((3, 2))
        for j in range(2):
            cols = [0, j+1]
            B = A[:, cols]
            beta[cols, j] = np.linalg.solve(B.T @ B + penalty[np.ix_(cols, cols)], B.T @ residual[:, j])
    else:
        beta = np.linalg.solve(A.T @ A + penalty, A.T @ residual)
    spec['beta'] = beta.tolist()
    return spec


def predict(raw, features, spec):
    p = np.atleast_2d(raw)
    if spec['kind'] != 'raw':
        p = p + design(p, features, spec) @ np.asarray(spec['beta'])
    return np.clip(p, 0, 1)


def metrics(pred, target, w, h):
    e = (pred-target) * [w-1, h-1]
    norm = np.linalg.norm(e, axis=1)
    return dict(mean_px=float(norm.mean()), median_px=float(np.median(norm)),
                p90_px=float(np.percentile(norm,90)),
                mean_1080p_px=float(np.linalg.norm((pred-target)*[1919,1079],axis=1).mean()),
                x_mae_px=float(np.abs(e[:,0]).mean()), y_mae_px=float(np.abs(e[:,1]).mean()),
                x_bias_px=float(e[:,0].mean()), y_bias_px=float(e[:,1].mean()))


def candidates(raw, feat, target):
    options = [('raw','raw',0,None), ('offset','offset',0,None),
               ('diagonal','diagonal',.3,None), ('affine','affine',.3,None),
               ('affine_strong','affine',2.,None)]
    for alpha in (3., 15.):
        # Relative iris positions and eye apertures; no absolute camera coordinates.
        options.append((f'eye_residual_{alpha:g}','features',alpha,[0,1,2,5,6,7]))
        options.append((f'full_residual_{alpha:g}','features',alpha,list(range(feat.shape[1]))))
    return {name:fit_candidate(raw,feat,target,kind,alpha,idx) for name,kind,alpha,idx in options}


def run(camera):
    import cv2, pygame, torch, mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    from live_test import load_model
    from gaze_features import extract_features, FEATURE_NAMES
    model, mean, scale = load_model()
    torch.set_num_threads(1)
    options = vision.FaceLandmarkerOptions(base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT/'face_landmarker.task')), running_mode=vision.RunningMode.IMAGE, num_faces=1, output_facial_transformation_matrixes=True)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        cap.release(); raise RuntimeError('Unable to open camera. Try --camera 1 or close other camera apps.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    pygame.init()
    screen=pygame.display.set_mode((0,0),pygame.FULLSCREEN)
    w,h=screen.get_size(); font=pygame.font.SysFont(None,28); clock=pygame.time.Clock()
    pygame.mouse.set_visible(False)
    rng=np.random.default_rng(43)
    train=np.array([(x,y) for y in (.1,.3,.5,.7,.9) for x in (.1,.3,.5,.7,.9)])
    val=np.array([(x,y) for y in (.18,.36,.64,.82) for x in (.18,.36,.64,.82)])
    train=train[rng.permutation(len(train))]; val=val[rng.permutation(len(val))[:12]]
    # Reproduce V1's test subset exactly: the RNG first shuffled the 9 calibration points.
    r1=np.random.default_rng(42); r1.permutation(9)
    test=np.array([(x,y) for y in (.22,.40,.65,.78) for x in (.22,.40,.65,.78)])[r1.permutation(16)[:12]]
    records=[]; frame_features=[]; frame_predictions=[]; frame_target_ids=[]
    def xy(p): return (int(p[0]*(w-1)),int(p[1]*(h-1)))
    def label(s,y): screen.blit(font.render(s,True,(230,230,230)),(16,y))
    def events():
        space=False
        for e in pygame.event.get():
            if e.type==pygame.QUIT or (e.type==pygame.KEYDOWN and e.key==pygame.K_ESCAPE): raise KeyboardInterrupt
            if e.type==pygame.KEYDOWN and e.key==pygame.K_SPACE: space=True
        return space
    def sample(detector):
        ok,frame=cap.read()
        if not ok: return None,None
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb)))
        f=extract_features(result,rgb.shape[1],rgb.shape[0])
        if f is None: return None,None
        with torch.inference_mode(): p=model(torch.from_numpy(((f-mean)/scale).astype(np.float32))[None]).numpy()[0]
        return (p,f) if np.isfinite(p).all() else (None,None)
    def intro(detector, lines, require_face=True):
        while True:
            go=events(); p,_=sample(detector)
            screen.fill((18,22,29))
            for i,line in enumerate(lines): label(line,20+36*i)
            label('Face detected' if p is not None else 'No face detected',20+36*len(lines))
            label('SPACE to begin | ESC to quit',56+36*len(lines)); pygame.display.flip(); clock.tick(30)
            if go and (p is not None or not require_face): return
    def collect(detector,stage,targets):
        for i,target in enumerate(targets):
            for attempt in range(5):
                ps=[]; fs=[]; screen.fill((18,22,29)); label(f'{stage}: {i+1}/{len(targets)} | Look at the dot | ESC quits',12)
                pygame.draw.circle(screen,(250,215,80),xy(target),10); pygame.draw.circle(screen,(255,255,255),xy(target),3)
                pygame.display.flip(); start=time.monotonic()
                while time.monotonic()-start<2.5:
                    events(); p,f=sample(detector)
                    elapsed=time.monotonic()-start
                    if 1.0<=elapsed<2.5 and p is not None: ps.append(p.copy()); fs.append(f.copy())
                    clock.tick(30)
                if len(ps)>=8: break
            else: raise RuntimeError('Too few valid webcam frames. Check face visibility and camera speed.')
            raw=np.median(ps,axis=0); feat=np.median(fs,axis=0)
            tid=len(records)
            records.append(dict(stage=stage,target=target.copy(),raw=raw,features=feat,valid_frames=len(ps)))
            frame_features.extend(fs); frame_predictions.extend(ps); frame_target_ids.extend([tid]*len(ps))
        selected=[q for q in records if q['stage']==stage]
        return tuple(np.asarray([q[key] for q in selected]) for key in ('raw','features','target'))
    def save_data():
        if not records: return
        np.savez_compressed(ROOT/'v2_personal_data.npz',X=np.array(frame_features),raw=np.array(frame_predictions),target_id=np.array(frame_target_ids),target=np.array([q['target'] for q in records]),stage=np.array([q['stage'] for q in records]),feature_names=np.array(FEATURE_NAMES),screen_size=np.array([w,h]))
    try:
        with vision.FaceLandmarker.create_from_options(options) as detector:
            intro(detector,['V2: 25 calibration targets, 12 validation targets, 12 final test targets.','Sit naturally. Keep your head reasonably steady, but do not strain.','Look at each dot until it disappears. No cursor is shown during measurement.'])
            pr,fr,tr=collect(detector,'calibration',train); save_data()
            specs=candidates(pr,fr,tr)
            intro(detector,['Calibration recorded. Next: independent validation.','The program will select the method with the lowest validation error.'])
            pv,fv,tv=collect(detector,'validation',val); save_data()
            scores={name:metrics(predict(pv,fv,s),tv,w,h) for name,s in specs.items()}
            best=min(scores,key=lambda k:scores[k]['mean_px'])
            intro(detector,[f'Selected: {best} (validation mean {scores[best]["mean_px"]:.1f} px).','Next: final independent test. The selected method is now frozen.'])
            pt,ft,tt=collect(detector,'test',test); save_data()
            preds={name:predict(pt,ft,s) for name,s in specs.items()}
            summary={'screen_width':w,'screen_height':h,'selected_method':best,'validation':scores,'test_raw':metrics(preds['raw'],tt,w,h),'test_selected':metrics(preds[best],tt,w,h),'test_all_exploratory':{name:metrics(v,tt,w,h) for name,v in preds.items()},'counts':{'calibration':len(train),'validation':len(val),'test':len(test)}}
            (ROOT/'v2_metrics.json').write_text(json.dumps(summary,indent=2))
            (ROOT/'v2_calibration.json').write_text(json.dumps({'selected_method':best,'spec':specs[best],'screen_size':[w,h],'camera':camera,'feature_names':FEATURE_NAMES},indent=2))
            with (ROOT/'v2_test.csv').open('w',newline='') as out:
                writer=csv.writer(out); writer.writerow(['target_x','target_y','raw_x','raw_y','selected_x','selected_y','raw_error_px','selected_error_px'])
                for t,a,b in zip(tt,preds['raw'],preds[best]): writer.writerow([*t,*a,*b,np.linalg.norm((a-t)*[w-1,h-1]),np.linalg.norm((b-t)*[w-1,h-1])])
            print(json.dumps(summary,indent=2))
            intro(detector,[f'Raw test error: {summary["test_raw"]["mean_px"]:.1f} px',f'Selected test error: {summary["test_selected"]["mean_px"]:.1f} px ({best})','Results saved. SPACE opens a preview.'], require_face=False)
            smooth=None; now0=time.monotonic(); aperture=np.median(fr[:,[2,7]],axis=0)
            while True:
                events(); p,f=sample(detector); now=time.monotonic(); dt=now-now0; now0=now
                screen.fill((18,22,29)); label(f'Red: raw | Green: selected + smoothing ({best}) | ESC quits',12)
                if p is not None and np.all(f[[2,7]]>np.maximum(.5*aperture,1e-5)):
                    corrected=predict(p,f,specs[best])[0]
                    if smooth is None: smooth=corrected
                    else:
                        speed=np.linalg.norm(corrected-smooth); tau=.12 if speed<.08 else .045
                        a=1-np.exp(-max(dt,0)/tau); smooth=smooth+a*(corrected-smooth)
                    pygame.draw.circle(screen,(240,80,80),xy(p),10,2)
                else: label('Tracking lost or possible blink: holding last prediction',45)
                if smooth is not None: pygame.draw.circle(screen,(80,240,130),xy(smooth),13,3)
                pygame.display.flip(); clock.tick(30)
    except KeyboardInterrupt:
        print('Exited. Completed target data saved when available.')
    finally:
        try:
            save_data()
        finally:
            cap.release()
            pygame.mouse.set_visible(True)
            pygame.quit()

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--camera',type=int,default=0); run(parser.parse_args().camera)
