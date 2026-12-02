import io,json,threading,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
ROOT=Path(__file__).parent/'models'
labels=json.loads((ROOT/'labels.json').read_text())
lock=threading.RLock(); detector=None; rf=None; cnn=None
Image.MAX_IMAGE_PIXELS=16000000
NAMES={'palm':'Palm — alaqan','two':'Two — eki','five':'Five — bes','four':'Four — tórt','three':'Three — úsh','index':'Index — kórsetkish barmaq','up':'Up — joqarı','down':'Down — tómen','ok':'OK'}
def points(im):
    global detector
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    if detector is None:
        detector=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(ROOT/'hand_landmarker.task')),running_mode=vision.RunningMode.IMAGE,num_hands=1,min_hand_detection_confidence=.45))
    rgb=np.ascontiguousarray(im); h,w=rgb.shape[:2]
    r=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    if not r.hand_landmarks:return None
    return np.array([[p.x*w,p.y*h,p.z*w] for p in r.hand_landmarks[0]],dtype=np.float32)
def features(p):
    p=p-p[0];p=p/max(float(np.linalg.norm(p[9])),1e-6)
    d=np.linalg.norm(p[:,None,:]-p[None,:,:],axis=-1)
    return np.r_[d[np.triu_indices(21,1)],p[:,1],np.abs(p[:,0])]
def geometry(p):
    # Conservative, scale-normalized landmark rules; not probabilities.
    scale=float(np.linalg.norm(p[9]-p[0]))
    if scale<1e-6 or not np.isfinite(p).all(): return ()
    def cosine(a,b,c):
        u=p[a]-p[b]; v=p[c]-p[b]
        return float(np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-6))
    def finger(m,j,k,t):
        a,b=cosine(m,j,k),cosine(j,k,t)
        reach=np.linalg.norm(p[t]-p[m])/scale
        if a<-.72 and b<-.65 and reach>.40: return 1
        if a>-.30 or (reach<.36 and b>-.75): return 0
        return -1
    f=tuple(finger(*q) for q in [(5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)])
    pinch=np.linalg.norm(p[4]-p[8])/scale
    if pinch<.28 and f[1:]==(1,1,1): return ('ok',)
    thumb_straight=cosine(2,3,4)<-.65
    thumb_away=np.linalg.norm(p[4]-p[5])/scale>.48
    thumb_open=thumb_straight and thumb_away
    thumb_closed=np.linalg.norm(p[4]-p[5])/scale<.38 or cosine(2,3,4)>-.20
    if f==(1,1,1,1):
        if thumb_open:
            # Palm and five are visually similar; use model if it agrees.
            gap=np.mean([np.linalg.norm(p[i]-p[j])/scale for i,j in [(8,12),(12,16),(16,20)]])
            return ('palm','five') if gap<.32 else ('five','palm')
        if thumb_closed:return ('four',)
    if f==(1,1,0,0) and thumb_closed:return ('two',)
    if f==(1,1,1,0) and thumb_closed:return ('three',)
    if f==(1,0,0,0) and thumb_closed:return ('index',)
    if f==(0,0,0,0) and thumb_open:
        dx,dy=(p[4]-p[2])[:2]
        if abs(dy)>1.5*abs(dx) and abs(dy)>.35*scale:
            return ('up' if dy<0 else 'down',)
    return ()
def scores(data,mode):
    global rf,cnn
    with Image.open(io.BytesIO(data)) as src:
        im=ImageOps.exif_transpose(src).convert('RGB')
    if mode=='rgb':
        im.thumbnail((1024,1024));p=points(im)
        if p is None:return None,'Qol tabılmadı'
        if rf is None:
            import joblib
            rf=joblib.load(ROOT/'landmark_model.joblib');rf.n_jobs=1
        probs=np.zeros(len(labels));probs[rf.classes_.astype(int)]=rf.predict_proba(features(p)[None,:])[0]
        candidates=geometry(p)
        # Rule-based fallback only when the RF does not agree confidently.
        if candidates and (labels[int(probs.argmax())] not in candidates or probs.max()<.5):
            name=candidates[0]
            return None,f'{NAMES.get(name,name)} — geometrik tekseriw (procent esaplanbadı)'
        return probs,None
    if mode!='ir':raise ValueError('Rejim nadurıs')
    if cnn is None:
        from tflite_runtime.interpreter import Interpreter
        cnn=Interpreter(model_path=str(ROOT/'gesture_cnn.tflite'),num_threads=1);cnn.allocate_tensors()
    # Same resize-with-pad concept as training. PIL interpolation may differ slightly from TensorFlow.
    gray=im.convert('L');w,h=gray.size;ratio=160/max(w,h);nw,nh=max(1,int(w*ratio)),max(1,int(h*ratio))
    a=np.zeros((160,160),np.float32);x=(160-nw)//2;y=(160-nh)//2
    a[y:y+nh,x:x+nw]=np.asarray(gray.resize((nw,nh),Image.Resampling.BILINEAR),dtype=np.float32)
    a=np.repeat(a[...,None],3,axis=-1)[None,...]
    cnn.set_tensor(cnn.get_input_details()[0]['index'],a);cnn.invoke()
    return cnn.get_tensor(cnn.get_output_details()[0]['index'])[0],None
def predict(images,mode='rgb'):
    if not images or len(images)>32:return '1–32 súwret júkleń'
    with lock:
        results=[scores(data,mode) for data in images]
    if len(results)==1 and results[0][1]:return results[0][1]
    if all(msg and msg==results[0][1] and 'geometrik tekseriw' in msg for _,msg in results):return results[0][1]
    if any(p is None for p,_ in results):
        messages=[msg for p,msg in results if p is None]
        if messages and all(m and m==messages[0] and 'geometrik tekseriw' in m for m in messages):
            valid=[p for p,_ in results if p is not None]
            if all(p.max()>=.5 and messages[0].startswith(NAMES.get(labels[int(p.argmax())],labels[int(p.argmax())])+' — geometrik') for p in valid):return messages[0]
        return 'Ishara anıqlanbadı — kadrlar sáykes emes'

    p=np.mean([p for p,_ in results],axis=0);i=int(p.argmax());c=float(p[i])
    if c<.5:return 'Ishara anıqlanbadı (50% dan tómen)'
    return f'{NAMES.get(labels[i],labels[i])} — {c:.1%}'
