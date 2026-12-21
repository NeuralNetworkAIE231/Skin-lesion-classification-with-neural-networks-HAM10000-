"""Custom web UI. Only trained checkpoints can produce predictions."""
import argparse
import base64
import io
import json
import os
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / 'app' / 'static'
MODEL = os.getenv('DERMA_MODEL', 'final_seed42')
LIMIT = 8 * 1024 * 1024
LOCK = threading.Lock()
NAMES = {'akiec': 'Actinic keratosis / intraepithelial carcinoma', 'bcc': 'Basal cell carcinoma', 'bkl': 'Benign keratosis-like lesion', 'df': 'Dermatofibroma', 'mel': 'Melanoma', 'nv': 'Melanocytic nevus', 'vasc': 'Vascular lesion'}
app = FastAPI(title='DermaVision AI', docs_url=None, redoc_url=None)
app.mount('/static', StaticFiles(directory=STATIC), name='static')


def checkpoint_ready():
    return all((ROOT / 'models' / (MODEL + suffix)).is_file() for suffix in ('.yaml', '.weights.h5'))


@lru_cache(maxsize=1)
def get_model():
    from src.predict import load_trained
    return load_trained(MODEL)


def read_json(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return None


@app.get('/')
def home():
    return FileResponse(STATIC / 'index.html')


@app.get('/api/status')
def status():
    return {'checkpoint_available': checkpoint_ready(), 'model': MODEL, 'classes': NAMES}


@app.get('/api/results')
def results():
    data = read_json(ROOT / 'experiments' / 'test_results.json')
    # Only expose aggregate metrics, never error-analysis images or original data.
    fields = ('accuracy', 'balanced_accuracy', 'macro_f1', 'recall_mel', 'roc_auc_ovr')
    metrics = {section: {name: {k: row.get(k) for k in fields} for name, row in data.get(section, {}).items()} for section in ('models', 'baselines')} if data else None
    return {'metrics': metrics, 'optimization': read_json(ROOT / 'experiments' / 'optimization.json'), 'generalization': generalization(), 'figures': [name for name in ('test_confusion_matrix.png', 'test_roc.png') if (ROOT / 'report' / 'figures' / name).is_file()]}


def generalization():
    """Aggregate second-dataset results written by src.generalization (mean over seeds only)."""
    out = []
    for path in sorted((ROOT / 'experiments').glob('generalization_*.json')):
        data = read_json(path)
        if not data or 'final_mean_std' not in data:
            continue
        mean = {k: v.get('mean') for k, v in data['final_mean_std'].items()}
        ham = data.get('ham10000_test_mean_std') or {}
        out.append({'dataset': data.get('dataset'), 'n_images': data.get('n_images'), 'seeds': len(data.get('models', {})),
                    'external': mean, 'ham10000_test': {k: v.get('mean') for k, v in ham.items()} or None})
    return out or None


@app.get('/api/figures/{name}')
def figure(name: str):
    if name not in ('test_confusion_matrix.png', 'test_roc.png'):
        raise HTTPException(404)
    path = ROOT / 'report' / 'figures' / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


def validated_jpeg(raw):
    """Only JPEG/PNG, <= 8 MB and 16 megapixels; normalize non-RGB inputs."""
    if len(raw) > LIMIT:
        raise HTTPException(413, 'Image exceeds 8 MB.')
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('JPEG', 'PNG') or im.width * im.height > 16_000_000:
                raise HTTPException(400, 'Use a JPEG or PNG under 16 megapixels.')
            im.load()
            buf = io.BytesIO()
            im.convert('RGB').save(buf, 'JPEG', quality=95)
            # Preserve JPEG bytes for identical original training/inference decoding.
            # Re-encode only PNG or non-RGB JPEG; metadata is not written to persistent storage.
            return raw if im.format == 'JPEG' and im.mode == 'RGB' else buf.getvalue()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, 'Invalid image file.')


@app.post('/api/predict')
def predict(file: UploadFile = File(...)):
    raw = file.file.read(LIMIT + 1)
    jpeg = validated_jpeg(raw)
    if not checkpoint_ready():
        raise HTTPException(503, 'No trained checkpoint yet. Add the trained weights and YAML to models/.')
    from src.predict import predict_image
    from src.gradcam import explain_image
    try:
        with LOCK, tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'image.jpg'
            path.write_bytes(jpeg)
            model, cfg = get_model()
            start = time.perf_counter()
            label, conf, probs = predict_image(path, cfg, model)
            elapsed = (time.perf_counter() - start) * 1000
            overlay = None
            try:
                im = explain_image(path, cfg, model, cfg['data']['classes'].index(label))
                buffer = io.BytesIO(); im.save(buffer, format='PNG')
                overlay = base64.b64encode(buffer.getvalue()).decode('ascii')
            except Exception:
                # Preserve real inference if explanation fails; never fabricate a heatmap.
                import logging
                logging.exception('Grad-CAM failed')
            return {'label': label, 'name': NAMES[label], 'confidence': conf, 'probabilities': [{'code': c, 'name': NAMES[c], 'value': p} for c, p in sorted(probs.items(), key=lambda v: -v[1])], 'ms': round(elapsed, 2), 'heatmap': overlay, 'model': MODEL}
    except Exception:
        import logging
        logging.exception('Inference failed')
        raise HTTPException(500, 'Inference failed. Check the checkpoint and server logs.')


if __name__ == '__main__':
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
