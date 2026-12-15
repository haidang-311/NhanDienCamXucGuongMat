"""Local API for the notebook's own CNN checkpoint. No random predictions."""
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse
import io
import warnings
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from flask import Flask, jsonify, request, render_template
from werkzeug.exceptions import RequestEntityTooLarge
from core import load_model, preprocess, CLASSES, VI

BASE = Path(__file__).resolve().parent
CHECKPOINT = BASE / 'models' / 'best.pt'
app = Flask(__name__, template_folder=str(BASE/'templates'), static_folder=str(BASE/'frontend'), static_url_path='')
MAX_IMAGE_BYTES = 5 * 1024 * 1024
app.config['MAX_CONTENT_LENGTH'] = MAX_IMAGE_BYTES + 64 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000
torch.set_num_threads(min(4, torch.get_num_threads()))
lock = Lock()
cache = {'stamp': None, 'model': None, 'meta': None}
detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def allowed_origin(origin):
    parsed = urlparse(origin)
    return parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1', '::1')

@app.before_request
def restrict_browser_origins():
    origin = request.headers.get('Origin')
    if origin and not allowed_origin(origin):
        return jsonify(error='Chỉ chấp nhận web chạy trên localhost.'), 403

@app.after_request
def cors(response):
    origin = request.headers.get('Origin')
    if origin and allowed_origin(origin):
        response.headers['Access-Control-Allow-Origin'] = origin
        response.headers['Vary'] = 'Origin'
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Cache-Control'] = 'no-store'
    return response

def get_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError('Chưa có models/best.pt. Hãy huấn luyện notebook trước.')
    stat = CHECKPOINT.stat()
    stamp = (stat.st_mtime_ns, stat.st_size)
    if stamp != cache['stamp']:
        model, meta = load_model(CHECKPOINT)
        if meta.get('subset'):
            raise ValueError('Checkpoint từ dữ liệu thử nhỏ. Hãy train RAF-DB đầy đủ với ALLOW_SUBSET=False.')
        cache.update(stamp=stamp, model=model, meta=meta)
    return cache['model']

@app.get('/')
def index():
    return render_template('index.html', page='home')

@app.get('/webcam')
def webcam():
    return render_template('index.html', page='webcam')

@app.get('/quet-anh')
def upload():
    return render_template('index.html', page='upload')

@app.get('/api/status')
def status():
    with lock:
        try:
            get_model()
            return jsonify(ready=True, message='CNN sẵn sàng', epoch=cache['meta'].get('epoch'))
        except Exception as exc:
            return jsonify(ready=False, message=str(exc))

@app.errorhandler(RequestEntityTooLarge)
def too_large(error):
    return jsonify(error='Ảnh quá lớn. Tối đa 5 MB.'), 413

@app.post('/api/predict')
def predict():
    file = request.files.get('image')
    if file is None:
        return jsonify(error='Thiếu ảnh trong trường image.'), 400
    raw = file.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        return too_large(None)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw), formats=('JPEG', 'PNG'))).convert('RGB')
            image.thumbnail((960, 960))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return jsonify(error='Ảnh không hợp lệ hoặc kích thước quá lớn.'), 400
    with lock:
        try:
            model = get_model()
        except Exception as exc:
            return jsonify(error=str(exc)), 503
        if request.form.get('aligned') == 'true':
            boxes = [(0, 0, image.width, image.height)]
        else:
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48,48))
        faces = []
        for x, y, w, h in sorted(boxes, key=lambda b: int(b[2])*int(b[3]), reverse=True)[:5]:
            x,y,w,h = map(int,(x,y,w,h))
            crop = image.crop((x,y,x+w,y+h))
            with torch.inference_mode():
                scores = model(preprocess(crop).unsqueeze(0)).softmax(1)[0].tolist()
            k = int(np.argmax(scores))
            faces.append(dict(box=[x,y,w,h], label=CLASSES[k], label_vi=VI[k],
                              score=scores[k], scores=scores))
    return jsonify(faces=faces, width=image.width, height=image.height,
                   labels=VI, message='OK' if faces else 'Chưa thấy khuôn mặt. Hãy thử nhìn thẳng và tăng ánh sáng.')

if __name__ == '__main__':
    import sys
    import webbrowser
    from werkzeug.serving import make_server

    with make_server('0.0.0.0', 5000, app, threaded=True) as server:
        url = 'http://127.0.0.1:5000/'
        print(url, flush=True)
        if '--open-browser' in sys.argv:
            webbrowser.open(url)
        server.serve_forever()
