#!/usr/bin/env python3
"""WAI-NSFW-Illustrious (SDXL) 出图，CPU bf16"""
import argparse
import gc
import json
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from PIL import Image

MODEL_PATH = os.environ.get("SD_MODEL", os.path.expanduser("~/models/wai_v14.safetensors"))
CONFIG_DIR = os.environ.get("SD_CONFIG", str(Path(__file__).resolve().parent / "configs" / "sdxl"))
OUT_DIR = os.environ.get("SD_OUT", os.path.expanduser("~/out"))

DEFAULT_NEG = os.environ.get("SD_NEG")
if DEFAULT_NEG is None:
    DEFAULT_NEG = (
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


RE_ATTENTION = re.compile(r"""
\\\(|
\\\)|
\\\[|
\\]|
\\\\|
\\|
\(|
\[|
:\s*([+-]?[.\d]+)\s*\)|
\)|
]|
[^\\()\[\]:]+|
:
""", re.X)


def parse_prompt_attention(text):
    """解析 (word:1.25) / (word) / [word] 权重语法，返回 [(text, weight), ...]。"""
    res = []
    round_brackets = []
    square_brackets = []
    round_mult = 1.1
    square_mult = 1 / 1.1

    def multiply_range(start, mult):
        for p in range(start, len(res)):
            res[p][1] *= mult

    for m in RE_ATTENTION.finditer(text):
        t = m.group(0)
        weight = m.group(1)

        if t.startswith("\\"):
            res.append([t[1:], 1.0])
        elif t == "(":
            round_brackets.append(len(res))
        elif t == "[":
            square_brackets.append(len(res))
        elif weight is not None and round_brackets:
            multiply_range(round_brackets.pop(), float(weight))
        elif t == ")" and round_brackets:
            multiply_range(round_brackets.pop(), round_mult)
        elif t == "]" and square_brackets:
            multiply_range(square_brackets.pop(), square_mult)
        else:
            res.append([t, 1.0])

    for pos in round_brackets:
        multiply_range(pos, round_mult)
    for pos in square_brackets:
        multiply_range(pos, square_mult)

    if not res:
        res = [["", 1.0]]

    i = 0
    while i + 1 < len(res):
        if res[i][1] == res[i + 1][1]:
            res[i][0] += res[i + 1][0]
            res.pop(i + 1)
        else:
            i += 1
    return res


def encode_long(pipe, text, chunk=75):
    """SDXL 双编码器长提示词：解析权重 + 分块编码 + token 级加权。"""
    segs = parse_prompt_attention(text)
    all_embs = []
    pooled = None

    for tok, enc, is_2 in (
        (pipe.tokenizer, pipe.text_encoder, False),
        (pipe.tokenizer_2, pipe.text_encoder_2, True),
    ):
        ids, wts = [], []
        for seg_text, w in segs:
            if not seg_text:
                continue
            t = tok(seg_text, truncation=False, add_special_tokens=False).input_ids
            if not t:
                continue
            ids.extend(t)
            wts.extend([w] * len(t))
        if not ids:
            ids, wts = [tok.eos_token_id], [1.0]

        outs = []
        for i in range(0, len(ids), chunk):
            c = ids[i:i + chunk]
            w = wts[i:i + chunk]
            inp_ids = [tok.bos_token_id] + c + [tok.eos_token_id]
            inp_w = [1.0] + w + [1.0]

            wt = torch.tensor(inp_w, dtype=torch.float32).view(1, -1, 1)
            t_ids = torch.tensor([inp_ids])

            if hasattr(enc, "embeddings") and hasattr(enc.embeddings, "token_embedding"):
                emb_layer = enc.embeddings.token_embedding
            elif hasattr(enc, "text_model"):
                emb_layer = enc.text_model.embeddings.token_embedding
            else:
                emb_layer = enc.get_input_embeddings()
            handle = emb_layer.register_forward_hook(
                lambda module, inputs, output, wt=wt: output * wt.to(output.dtype)
            )
            try:
                with torch.inference_mode():
                    o = enc(t_ids, output_hidden_states=True)
            finally:
                handle.remove()

            outs.append(o.hidden_states[-2])
            if is_2:
                pooled = o.text_embeds
        all_embs.append(torch.cat(outs, dim=1))

    L = max(e.shape[1] for e in all_embs)
    padded = [torch.nn.functional.pad(e, (0, 0, 0, L - e.shape[1])) if e.shape[1] < L else e for e in all_embs]
    return torch.cat(padded, dim=-1), pooled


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
    ap.add_argument("--plain", action="store_true", help="不走 encode_long，用 pipeline 默认 77 token 编码")
    ap.add_argument("--sampler", default="dpmpp", choices=["dpmpp", "euler_a"], help="采样器 dpmpp=DPM++2M Karras / euler_a=Euler a")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.width % 8 or args.height % 8:
        raise SystemExit("宽高必须是 8 的倍数")

    torch.set_num_threads(args.threads or max(1, os.cpu_count() or 1))
    torch.set_grad_enabled(False)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    log(f"尺寸 {args.width}x{args.height} 步数 {args.steps} CFG {args.cfg}")

    pipe = build_pipe(dtype)
    if args.sampler == "euler_a":
        from diffusers import EulerAncestralDiscreteScheduler
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        log("sampler: Euler a (EulerAncestralDiscrete)")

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
        try:
            procs = sorted({type(v).__name__ for v in pipe.unet.attn_processors.values()})
            log("attn processors: " + ",".join(procs))
            scales = sorted({round(float(getattr(v, "scale", -1)), 3) for v in pipe.unet.attn_processors.values() if hasattr(v, "scale")})
            log(f"attn scales: {scales}")
        except Exception as e:
            log(f"attn proc log fail: {e}")

    if ip_embeds is None:
        pipe.enable_attention_slicing("max")

    cond = {"prompt": args.prompt, "negative_prompt": args.neg}
    if args.plain:
        log("plain 模式：pipeline 默认 77 token 编码")
        try:
            for nm, tk in (("tok1", pipe.tokenizer), ("tok2", pipe.tokenizer_2)):
                npos = len(tk(args.prompt, truncation=False, add_special_tokens=False).input_ids)
                nneg = len(tk(args.neg, truncation=False, add_special_tokens=False).input_ids)
                log(f"plain {nm}: prompt={npos} neg={nneg} tokens (max 75)")
        except Exception as e:
            log(f"token 计数失败: {e}")
    else:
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
            try:
                segs = parse_prompt_attention(args.prompt)
                nw = sum(1 for _, w in segs if abs(w - 1.0) > 1e-6)
                log(f"权重解析: {len(segs)} 段, {nw} 段带权重, max_w={max((w for _, w in segs), default=1.0):.2f}")
            except Exception as e:
                log(f"权重解析日志失败: {e}")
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
