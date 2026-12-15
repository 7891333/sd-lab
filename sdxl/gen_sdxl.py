#!/usr/bin/env python3
"""WAI-NSFW-Illustrious (SDXL) 出图，CPU bf16"""
import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from PIL import Image

MODEL_PATH = os.environ.get("SD_MODEL", os.path.expanduser("~/models/wai_v14.safetensors"))
CONFIG_DIR = os.environ.get("SD_CONFIG", str(Path(__file__).resolve().parent / "configs" / "sdxl"))
OUT_DIR = os.environ.get("SD_OUT", os.path.expanduser("~/out"))

DEFAULT_NEG = os.environ.get("SD_NEG") or (
    "(worst quality, low quality:1.4), (lowres:1.2), blurry, jpeg artifacts, "
    "watermark, signature, text, bad anatomy, bad hands, extra digits, "
    "fused fingers, extra limbs, censored, mosaic censoring, bar censor, pubic hair"
)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_pipe(dtype):
    from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler

    if not Path(MODEL_PATH).is_file():
        raise SystemExit(f"模型不存在: {MODEL_PATH}")
    log(f"加载模型 {Path(MODEL_PATH).name} ({dtype})")
    pipe = StableDiffusionXLPipeline.from_single_file(
        MODEL_PATH,
        config=CONFIG_DIR,
        torch_dtype=dtype,
        local_files_only=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++"
    )
    pipe.to("cpu")
    pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
        pipe.enable_vae_tiling()
    else:
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
    return pipe


def load_ref(ref: str) -> Image.Image:
    if ref.startswith("http"):
        import io
        import urllib.request

        with urllib.request.urlopen(ref, timeout=90) as r:
            return Image.open(io.BytesIO(r.read())).convert("RGB")
    return Image.open(ref).convert("RGB")


def encode_long(pipe, text, chunk=75):
    """SDXL 双编码器长提示词：按 77 token 分块编码后拼接。"""
    all_embs = []
    pooled = None
    for tok, enc, is_2 in (
        (pipe.tokenizer, pipe.text_encoder, False),
        (pipe.tokenizer_2, pipe.text_encoder_2, True),
    ):
        ids = tok(text, truncation=False, add_special_tokens=False).input_ids
        pieces = [ids[i:i + chunk] for i in range(0, len(ids), chunk)] or [[]]
        outs = []
        for c in pieces:
            inp = torch.tensor([[tok.bos_token_id] + c + [tok.eos_token_id]])
            with torch.inference_mode():
                o = enc(inp, output_hidden_states=True)
            outs.append(o.hidden_states[-2])
            if is_2:
                pooled = o.text_embeds
        all_embs.append(torch.cat(outs, dim=1))
    return torch.cat(all_embs, dim=-1), pooled


def compute_ip_embeds(pipe, ref_img):
    from transformers import CLIPImageProcessor

    enc_dir = os.path.join(os.environ.get("SD_IPADAPTER", "/home/runner/ipadapter"), "models/image_encoder")
    try:
        proc = CLIPImageProcessor.from_pretrained(enc_dir)
    except Exception:
        proc = CLIPImageProcessor()
    px = proc(images=ref_img, return_tensors="pt").pixel_values
    dtype = next(pipe.image_encoder.parameters()).dtype
    px = px.to(dtype)
    with torch.inference_mode():
        emb = pipe.image_encoder(px, output_hidden_states=True).hidden_states[-2]
        neg = pipe.image_encoder(torch.zeros_like(px), output_hidden_states=True).hidden_states[-2]
    log(f"ip embeds {tuple(emb.shape)}")
    return [torch.cat([neg, emb], dim=0)]


def save(img, seed, idx, meta):
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}_{seed}_{idx}.png")
    img.save(p)
    with open(p + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--neg", default=DEFAULT_NEG)
    ap.add_argument("-W", "--width", type=int, default=832)
    ap.add_argument("-H", "--height", type=int, default=1216)
    ap.add_argument("-s", "--steps", type=int, default=24)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("-n", "--num", type=int, default=1)
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16"])
    ap.add_argument("--ref", default="", help="参考图 URL 或本地路径，启用 IP-Adapter")
    ap.add_argument("--ref-scale", type=float, default=0.6, help="参考图影响强度 0-1")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.width % 8 or args.height % 8:
        raise SystemExit("宽高必须是 8 的倍数")

    torch.set_num_threads(args.threads or max(1, os.cpu_count() or 1))
    torch.set_grad_enabled(False)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    log(f"尺寸 {args.width}x{args.height} 步数 {args.steps} CFG {args.cfg}")

    pipe = build_pipe(dtype)

    ref_img = None
    ip_embeds = None
    if args.ref:
        ip_dir = os.environ.get("SD_IPADAPTER", "/home/runner/ipadapter")
        log(f"加载 IP-Adapter（强度 {args.ref_scale}）")
        pipe.load_ip_adapter(
            ip_dir,
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.safetensors",
            image_encoder_folder="models/image_encoder",
        )
        pipe.set_ip_adapter_scale(args.ref_scale)
        ref_img = load_ref(args.ref)
        log(f"参考图 {ref_img.size}")
        ip_embeds = compute_ip_embeds(pipe, ref_img)

    if ip_embeds is None:
        pipe.enable_attention_slicing("max")

    cond = {"prompt": args.prompt, "negative_prompt": args.neg}
    try:
        pe, pp = encode_long(pipe, args.prompt)
        ne, npool = encode_long(pipe, args.neg)
        if pe.shape[1] != ne.shape[1]:
            L = max(pe.shape[1], ne.shape[1])
            if pe.shape[1] < L:
                pe = torch.nn.functional.pad(pe, (0, 0, 0, L - pe.shape[1]))
            if ne.shape[1] < L:
                ne = torch.nn.functional.pad(ne, (0, 0, 0, L - ne.shape[1]))
        cond = {
            "prompt_embeds": pe.to(dtype),
            "pooled_prompt_embeds": pp.to(dtype),
            "negative_prompt_embeds": ne.to(dtype),
            "negative_pooled_prompt_embeds": npool.to(dtype),
        }
        log(f"长提示词分块编码 seq={tuple(pe.shape)}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        log(f"长提示词编码失败，回退默认: {e}")

    ok = []
    for i in range(args.num):
        seed = (args.seed + i) if args.seed >= 0 else random.randint(1, 2**31 - 1)
        t0 = time.time()
        try:
            log(f"[{i+1}/{args.num}] seed={seed}")
            with torch.inference_mode():
                kw = {"ip_adapter_image_embeds": ip_embeds} if ip_embeds is not None else {}
                res = pipe(
                    **cond,
                    width=args.width,
                    height=args.height,
                    num_inference_steps=args.steps,
                    guidance_scale=args.cfg,
                    generator=torch.Generator("cpu").manual_seed(seed),
                    **kw,
                )
            img = res.images[0]
            del res
            gc.collect()
            meta = {
                "prompt": args.prompt, "negative": args.neg, "seed": seed,
                "steps": args.steps, "cfg": args.cfg,
                "size": [args.width, args.height], "model": MODEL_PATH,
                "cost_sec": round(time.time() - t0, 1),
            }
            p = save(img, seed, i + 1, meta)
            ok.append(p)
            log(f"完成 {time.time() - t0:.0f}s -> {p}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            log(f"失败: {e}")
            gc.collect()
    for p in ok:
        print("FILE " + p)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
