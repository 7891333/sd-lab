#!/usr/bin/env python3
"""WD14 Tagger: image -> Danbooru tags (prompt 反推)"""
import argparse
import io
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image
import onnxruntime as rt
import huggingface_hub

KAOMOJIS = [
    "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<",
    "3_3", "6_9", ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||",
]


def load_labels(df):
    name_series = df["name"]
    name_series = name_series.map(lambda x: x.replace("_", " ") if x not in KAOMOJIS else x)
    tag_names = name_series.tolist()
    rating_idx = list(np.where(df["category"] == 9)[0])
    general_idx = list(np.where(df["category"] == 0)[0])
    character_idx = list(np.where(df["category"] == 4)[0])
    return tag_names, rating_idx, general_idx, character_idx


def prepare_image(image, target_size):
    if image.mode != "RGB":
        canvas = Image.new("RGBA", image.size, (255, 255, 255))
        canvas.alpha_composite(image.convert("RGBA"))
        image = canvas.convert("RGB")
    w, h = image.size
    max_dim = max(w, h)
    pad_left = (max_dim - w) // 2
    pad_top = (max_dim - h) // 2
    padded = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
    padded.paste(image, (pad_left, pad_top))
    if max_dim != target_size:
        padded = padded.resize((target_size, target_size), Image.BICUBIC)
    arr = np.asarray(padded, dtype=np.float32)
    arr = arr[:, :, ::-1]  # RGB -> BGR
    return np.expand_dims(arr, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="image url or local path")
    ap.add_argument("--model", default="SmilingWolf/wd-eva02-large-tagger-v3")
    ap.add_argument("--thresh", type=float, default=0.35)
    ap.add_argument("--char-thresh", type=float, default=0.85)
    ap.add_argument("--top", type=int, default=60)
    args = ap.parse_args()

    csv_path = huggingface_hub.hf_hub_download(args.model, "selected_tags.csv")
    model_path = huggingface_hub.hf_hub_download(args.model, "model.onnx")
    df = pd.read_csv(csv_path)
    tag_names, rating_idx, general_idx, character_idx = load_labels(df)

    sess = rt.InferenceSession(model_path)
    _, height, width, _ = sess.get_inputs()[0].shape

    if args.image.startswith("http"):
        with urllib.request.urlopen(args.image, timeout=120) as r:
            img = Image.open(io.BytesIO(r.read()))
    else:
        img = Image.open(args.image)
    img = img.convert("RGB")

    arr = prepare_image(img, height)
    input_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    preds = sess.run([out_name], {input_name: arr})[0][0].astype(float)

    ratings = {tag_names[i]: float(preds[i]) for i in rating_idx}
    print("RATING:", sorted(ratings.items(), key=lambda x: -x[1])[:2])

    chars = [(tag_names[i], float(preds[i])) for i in character_idx if preds[i] > args.char_thresh]
    chars.sort(key=lambda x: -x[1])
    print("CHARACTERS:", [c[0] for c in chars])

    gen = [(tag_names[i], float(preds[i])) for i in general_idx if preds[i] > args.thresh]
    gen.sort(key=lambda x: -x[1])
    print("TAGS(%d):" % len(gen), ", ".join(t for t, _ in gen[:args.top]))

    # 可直接当 prompt 用（按分数降序，过滤掉过长的）
    prompt = ", ".join(t for t, _ in gen)
    print("PROMPT_LEN_CHARS:", len(prompt))
    print("=== PROMPT ===")
    print(prompt)


if __name__ == "__main__":
    main()
