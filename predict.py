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
    scale=max(float(np.linalg.norm(p[9]-p[0])),1e-6)
    pinch=np.linalg.norm(p[4]-p[8])/scale
    def straight(a,b,c):
        u=p[a]-p[b];v=p[c]-p[b];return np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-6)
    return pinch<.32 and sum(straight(*t)<-.70 for t in [(9,10,12),(13,14,16),(17,18,20)])>=2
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
        # Preserve geometric OK fallback, but never invent confidence.
        if geometry(p) and (labels[int(probs.argmax())]!='ok' or probs.max()<.5):return None,'OK — geometrik tekseriw (procent esaplanbadı)'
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
    if all(msg and msg.startswith('OK') for _,msg in results):return results[0][1]
    if any(p is None for p,_ in results):return 'Ishara anıqlanbadı'
    p=np.mean([p for p,_ in results],axis=0);i=int(p.argmax());c=float(p[i])
    if c<.5:return 'Ishara anıqlanbadı (50% dan tómen)'
    return f'{NAMES.get(labels[i],labels[i])} — {c:.1%}'
