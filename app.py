import os,hmac,logging,threading,queue
import requests
from flask import Flask,request,jsonify,send_file,abort
from waitress import serve
from predict import predict
app=Flask(__name__);app.config['MAX_CONTENT_LENGTH']=20*1024*1024
TOKEN=os.getenv('BOT_TOKEN','');SECRET=os.getenv('WEBHOOK_SECRET','');BASE=os.getenv('RENDER_EXTERNAL_URL','').rstrip('/')
updates=queue.Queue(maxsize=8)
def tg(method,**kwargs):
    r=requests.post(f'https://api.telegram.org/bot{TOKEN}/{method}',json=kwargs,timeout=20);r.raise_for_status();j=r.json()
    if not j.get('ok'):raise RuntimeError('Telegram API error')
    return j['result']
def reply(chat,text):tg('sendMessage',chat_id=chat,text=text)
def process(u):
    m=u.get('message',{});chat=m.get('chat',{}).get('id')
    if not chat:return
    if m.get('text','').startswith(('/start','/help')):
        return reply(chat,'Sálem! Gesture AI botına xosh keldińiz! 🤖\n\nQol isharasınıń súwretin jiberiń. Bot ápiwayı hám infraqızıl súwretlerdi avtomatik analizleydi.\n\n🌐 https://qol-ai.onrender.com')
    photo=m.get('photo');doc=m.get('document',{})
    f=photo[-1] if photo else doc if doc.get('mime_type','').startswith('image/') else None
    if not f:return reply(chat,'Qol súwretin jiberiń.')
    if f.get('file_size',0)>10*1024*1024:return reply(chat,'Súwret 10 MB dan úlken bolmasın.')
    path=tg('getFile',file_id=f['file_id'])['file_path']
    r=requests.get(f'https://api.telegram.org/file/bot{TOKEN}/{path}',timeout=30);r.raise_for_status()
    if len(r.content)>10*1024*1024:return reply(chat,'Súwret júdá úlken.')
    try: result=predict([r.content],'ir' if m.get('caption','').strip().startswith('/ir') else 'rgb')
    except Exception: result='Súwretti analizlewde qáte. Qayta sınap kóriń.';logging.error('Prediction failed')
    reply(chat,result)
def worker():
    while True:
        u=updates.get()
        try:process(u)
        except Exception:logging.error('Telegram update failed')
        finally:updates.task_done()
@app.get('/')
def home():return send_file('index.html')
@app.get('/health')
def health():return 'OK'
@app.post('/predict')
def prediction():
    try:
        fs=request.files.getlist('images')
        if not 1<=len(fs)<=32:return jsonify(result='1–32 súwret júkleń'),400
        return jsonify(result=predict([f.read() for f in fs],request.form.get('mode','rgb')))
    except Exception:
        logging.exception('Website prediction failed');return jsonify(result='Analizlewde qáte. Server logın tekseriń.'),500
@app.post('/telegram')
def webhook():
    if not TOKEN or not SECRET or not hmac.compare_digest(request.headers.get('X-Telegram-Bot-Api-Secret-Token',''),SECRET):abort(403)
    try:updates.put_nowait(request.get_json(force=True))
    except queue.Full:return 'busy',503
    return 'OK'
if __name__=='__main__':
    if TOKEN and SECRET and BASE:
        threading.Thread(target=worker,daemon=True).start()
        try:tg('setWebhook',url=BASE+'/telegram',secret_token=SECRET,allowed_updates=['message'],max_connections=1);print('Telegram webhook registered')
        except Exception:print('Webhook registration failed; check token, secret and URL')
    else:print('Telegram disabled: set BOT_TOKEN and WEBHOOK_SECRET')
    serve(app,host='0.0.0.0',port=int(os.getenv('PORT','10000')),threads=4)
