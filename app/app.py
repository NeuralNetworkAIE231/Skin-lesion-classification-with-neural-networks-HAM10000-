"""Live demo (spec 3.7): upload a skin-lesion photo, get the 7 class probabilities.
Owner: Evaluation & Deployment Engineer.

Run from the project root:
    python -m app.app                          # local: open the printed http://127.0.0.1 link
    python -m app.app --share                  # Colab: prints a public *.gradio.live link
    python -m app.app --model final_seed42

It only calls src.predict (load_trained + predict_image), so the demo uses exactly the same
preprocessing as training. Course project, NOT a diagnostic tool.
"""
import argparse
import time

import gradio as gr

from src.predict import load_trained, predict_image

FULL_NAMES = {"akiec": "actinic keratosis / intraepithelial carcinoma", "bcc": "basal cell carcinoma",
              "bkl": "benign keratosis-like lesion", "df": "dermatofibroma", "mel": "melanoma",
              "nv": "melanocytic nevus, i.e. a mole", "vasc": "vascular lesion"}


def build_app(model_name):
    """Gradio interface: image in, class probabilities + inference time out."""
    model, cfg = load_trained(model_name)

    def classify(image_path):
        start = time.perf_counter()
        label, conf, probs = predict_image(image_path, cfg, model)
        ms = 1000 * (time.perf_counter() - start)
        named = {f"{c} ({FULL_NAMES[c]})": p for c, p in probs.items()}
        return named, f"Prediction: {label} with {conf:.1%} confidence, in {ms:.0f} ms."

    return gr.Interface(
        fn=classify,
        inputs=gr.Image(type="filepath", label="Dermatoscopic image (.jpg)"),
        outputs=[gr.Label(num_top_classes=3, label="Top 3 classes"), gr.Textbox(label="Details")],
        title="Skin lesion classifier (HAM10000)",
        description=f"Model: {model_name}. Student project for a neural networks course. "
                    "NOT a medical device: do not use it to make health decisions.",
    )


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="final_seed42")
    ap.add_argument("--share", action="store_true", help="public link (needed on Colab)")
    args = ap.parse_args()
    build_app(args.model).launch(share=args.share)


if __name__ == "__main__":
    main()
