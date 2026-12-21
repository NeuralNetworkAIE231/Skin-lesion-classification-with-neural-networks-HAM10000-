import numpy as np
import pandas as pd
import pytest
from PIL import Image

tf=pytest.importorskip('tensorflow')
from src.data import load_image, preprocess_for_model, split
from src.config import load_config
from src.models import build_model
from src.gradcam import heatmap


def test_preprocessing(tmp_path):
    p=tmp_path/'image.jpg'; Image.new('RGB',(20,15),(255,0,0)).save(p)
    x=load_image(str(p),32)
    assert tuple(x.shape)==(32,32,3)
    assert float(tf.reduce_min(x))>=0 and float(tf.reduce_max(x))<=1
    cfg=load_config('configs/model_a_cnn.yaml')
    np.testing.assert_allclose(preprocess_for_model(x,cfg),x)
    cfg['model']['name']='vgg16_frozen'
    np.testing.assert_allclose(preprocess_for_model(x,cfg),tf.keras.applications.vgg16.preprocess_input(x*255))


def test_group_split():
    cfg=load_config('configs/base.yaml')
    rows=[dict(lesion_id=f'{c}-{i}', image_id=f'{c}-{i}-{j}', dx=c) for c in cfg['data']['classes'] for i in range(30) for j in range(2)]
    parts=split(pd.DataFrame(rows),cfg)
    assert sum(map(len,parts.values()))==len(rows)
    assert not set(parts['train'].lesion_id)&set(parts['test'].lesion_id)


@pytest.mark.parametrize('config',['model_a_cnn','model_b_vgg16_frozen','model_c_vgg16_finetune'])
def test_architecture_and_cam(config):
    cfg=load_config(f'configs/{config}.yaml'); cfg['data']['image_size']=32
    cfg['model']['pretrained_weights']=None
    model=build_model(cfg,7); x=tf.random.uniform((1,32,32,3))
    p=model(x,training=False).numpy()
    assert p.shape==(1,7); np.testing.assert_allclose(p.sum(),1,atol=1e-5)
    cam=heatmap(model,x)
    assert cam.ndim==2 and np.isfinite(cam).all() and cam.min()>=0 and cam.max()<=1.000001
