import io
from PIL import Image
from fastapi.testclient import TestClient
from app import web

client=TestClient(web.app)

def image_bytes():
    b=io.BytesIO(); Image.new('RGB',(20,20),'green').save(b,'PNG'); return b.getvalue()

def test_home_and_assets():
    assert client.get('/').status_code==200
    assert 'DermaVision' in client.get('/').text
    assert client.get('/static/style.css').status_code==200
    assert client.get('/static/app.js').status_code==200

def test_status_and_results():
    assert 'checkpoint_available' in client.get('/api/status').json()
    assert 'metrics' in client.get('/api/results').json()
    assert client.get('/api/figures/private.png').status_code==404

def test_no_fake_predictions(monkeypatch):
    monkeypatch.setattr(web,'checkpoint_ready',lambda:False)
    r=client.post('/api/predict',files={'file':('test.png',image_bytes(),'image/png')})
    assert r.status_code==503
    assert 'probabilities' not in r.json()

def test_invalid_upload():
    assert client.post('/api/predict',files={'file':('bad.png',b'not a picture','image/png')}).status_code==400

def test_png_conversion():
    assert web.validated_jpeg(image_bytes()).startswith(b'\xff\xd8')

def test_generalization_results_are_aggregate_only(tmp_path, monkeypatch):
    import json
    (tmp_path / 'experiments').mkdir()
    (tmp_path / 'experiments' / 'generalization_isic2019_test.json').write_text(json.dumps({
        'dataset': 'isic2019_test', 'n_images': 3, 'models': {'final_seed42': {}},
        'final_mean_std': {'balanced_accuracy': {'mean': 0.5, 'std': 0.0}}}))
    monkeypatch.setattr(web, 'ROOT', tmp_path)
    g = client.get('/api/results').json()['generalization']
    assert g == [{'dataset': 'isic2019_test', 'n_images': 3, 'seeds': 1,
                  'external': {'balanced_accuracy': 0.5}, 'ham10000_test': None}]
