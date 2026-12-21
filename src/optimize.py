"""Post-training TFLite dynamic-range quantization and paired CPU validation benchmark."""
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, f1_score
from src.config import ROOT
from src.data import load_image, preprocess_for_model, load_metadata, clean, split
from src.predict import load_trained


def convert(model, path):
    # Export an inference-only SavedModel, then quantize weights without calibration data.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        model.export(tmp)
        converter = tf.lite.TFLiteConverter.from_saved_model(tmp)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        path.write_bytes(converter.convert())


def benchmark(name, threads=1):
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(threads)
    model, cfg = load_trained(name)
    out = ROOT / 'models' / (name + '.tflite')
    convert(model, out)
    interpreter = tf.lite.Interpreter(model_path=str(out), num_threads=threads)
    interpreter.allocate_tensors()
    inp, output = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    val = split(clean(load_metadata(cfg)), cfg)['val']
    if val.empty:
        raise ValueError('Validation split empty')
    def original(x):
        return model(x, training=False).numpy()[0]
    def optimized(x):
        interpreter.set_tensor(inp['index'], x.astype(inp['dtype']))
        interpreter.invoke()
        return interpreter.get_tensor(output['index'])[0]
    def prepare(path):
        return np.asarray(preprocess_for_model(load_image(path, cfg['data']['image_size'])[None, ...], cfg), dtype=np.float32)
    warm = prepare(val.iloc[0]['path'])
    for _ in range(3): original(warm); optimized(warm)
    times = [[], []]; predictions = [[], []]
    for i, path in enumerate(val['path']):
        x = prepare(path) # same input; benchmark excludes decoding/preprocessing for both
        runners = [original, optimized]
        for k in ([0, 1] if i % 2 == 0 else [1, 0]):
            start = time.perf_counter(); p = runners[k](x); times[k].append((time.perf_counter()-start)*1000)
            predictions[k].append(int(np.argmax(p)))
    y = val['label'].to_numpy()
    def summary(k, size):
        return dict(size_mb=round(size/1e6, 4), mean_ms=round(float(np.mean(times[k])), 3), median_ms=round(float(np.median(times[k])), 3), balanced_accuracy=float(balanced_accuracy_score(y,predictions[k])), macro_f1=float(f1_score(y,predictions[k],average='macro',zero_division=0)))
    result = dict(model=name, split='validation', samples=len(y), device='CPU / '+platform.machine(), threads=threads, timing='model-only, warmed, batch 1', method='dynamic-range quantization; Keras weights file vs TFLite artifact', original=summary(0,(ROOT/'models'/(name+'.weights.h5')).stat().st_size), optimized=summary(1,out.stat().st_size), prediction_agreement=float(np.mean(np.array(predictions[0])==np.array(predictions[1]))))
    report=ROOT/'experiments'/'optimization.json'; report.parent.mkdir(exist_ok=True); report.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',default='final_seed42'); p.add_argument('--threads',type=int,default=1); a=p.parse_args(); benchmark(a.model,a.threads)
