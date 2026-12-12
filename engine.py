import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
from PIL import Image

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

INFINITETALK_DIR = os.environ.get("INFINITETALK_DIR", "/workspace/InfiniteTalk")
if INFINITETALK_DIR not in sys.path:
    sys.path.insert(0, INFINITETALK_DIR)


def patch_infinitetalk_compat():
    """Patch Python 3.11 / diffusers / native SageAttention dtype compatibility."""
    mt_path = Path(INFINITETALK_DIR) / "wan" / "multitalk.py"
    if mt_path.exists():
        src = mt_path.read_text(encoding="utf-8")
        changed = False
        if "from inspect import ArgSpec" in src and "# from inspect import ArgSpec" not in src:
            src = src.replace("from inspect import ArgSpec", "# from inspect import ArgSpec")
            changed = True
        old_imp = "from diffusers.models.modeling_utils import no_init_weights, ContextManagers"
        new_imp = "from transformers.modeling_utils import no_init_weights, ContextManagers"
        if old_imp in src:
            src = src.replace(old_imp, new_imp)
            changed = True
        if changed:
            mt_path.write_text(src, encoding="utf-8")

    # Fix native sageattn dtype mismatches in multitalk_model.py (q/k/v must share exact dtype)
    mm_path = Path(INFINITETALK_DIR) / "wan" / "modules" / "multitalk_model.py"
    if mm_path.exists():
        src = mm_path.read_text(encoding="utf-8")
        changed = False
        replacements = [
            (
                "sageattn(q.to(torch.bfloat16), k.to(torch.bfloat16), v, tensor_layout='NHD')",
                "sageattn(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), tensor_layout='NHD')",
            ),
            (
                "sageattn(q, k_img, v_img, tensor_layout='NHD')",
                "sageattn(q.to(torch.bfloat16), k_img.to(torch.bfloat16), v_img.to(torch.bfloat16), tensor_layout='NHD')",
            ),
            (
                "sageattn(q, k, v, tensor_layout='NHD')",
                "sageattn(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), tensor_layout='NHD')",
            ),
        ]
        for old_s, new_s in replacements:
            if old_s in src:
                src = src.replace(old_s, new_s)
                changed = True
        if changed:
            mm_path.write_text(src, encoding="utf-8")


@torch.no_grad()
def apply_lora_to_fp8_model(model: torch.nn.Module, lora_path: str, alpha: float = 1.0, device: str = "cuda"):
    """Apply Wan/LightX2V LoRA weights onto an optimum-quanto FP8 quantized WanModel."""
    from safetensors import safe_open
    from optimum.quanto import quantize_weight, absmax_scale

    t0 = time.time()
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        lora_weights = {k: f.get_tensor(k) for k in f.keys()}

    prefix = "diffusion_model."
    lora_pairs = {}
    for key in lora_weights.keys():
        if key.endswith("lora_down.weight") and key.startswith(prefix):
            base_name = key[len(prefix):].replace("lora_down.weight", "weight")
            b_key = key.replace("lora_down.weight", "lora_up.weight")
            if b_key in lora_weights:
                lora_pairs[base_name] = (key, b_key)
        elif key.endswith("diff_b") and key.startswith(prefix):
            base_name = key[len(prefix):].replace("diff_b", "bias")
            lora_pairs[base_name] = key
        elif key.endswith("diff") and key.startswith(prefix):
            base_name = key[len(prefix):].replace("diff", "weight")
            lora_pairs[base_name] = key

    def get_parent_and_attr(root, full_name):
        parts = full_name.split(".")
        cur = root
        for part in parts[:-1]:
            cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
        return cur, parts[-1]

    q_count = 0
    fp_count = 0
    for name, entry in lora_pairs.items():
        parent, attr = get_parent_and_attr(model, name)
        param = getattr(parent, attr)
        if isinstance(entry, tuple):
            lora_a = lora_weights[entry[0]].to(device=device, dtype=torch.bfloat16)
            lora_b = lora_weights[entry[1]].to(device=device, dtype=torch.bfloat16)
            delta = torch.matmul(lora_b, lora_a) * alpha
        else:
            delta = lora_weights[entry].to(device=device, dtype=torch.bfloat16) * alpha

        if hasattr(param, "dequantize") and hasattr(param, "qtype"):
            orig_dev = param.device
            qtype = param.qtype
            axis = param.axis
            w = param.to(device).dequantize().to(torch.bfloat16)
            w.add_(delta)
            scale = absmax_scale(w, qtype, axis)
            qw = quantize_weight(w, qtype=qtype, axis=axis, scale=scale).to(orig_dev)
            setattr(parent, attr, torch.nn.Parameter(qw, requires_grad=False))
            q_count += 1
        else:
            param.data.add_(delta.to(device=param.device, dtype=param.dtype))
            fp_count += 1

    del lora_weights
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[InfiniteTalkEngine] Merged LightX2V LoRA into FP8 model in {time.time() - t0:.1f}s "
        f"(QLinear={q_count}, standard={fp_count})",
        flush=True,
    )


def check_sageattention_available() -> bool:
    """Check if native SageAttention is enabled and importable (InfiniteTalk uses it natively)."""
    if os.environ.get("ENABLE_SAGEATTENTION", "1") != "1":
        sys.modules["sageattention"] = None  # disable native import in multitalk_model.py
        print("[InfiniteTalkEngine] SageAttention disabled by env, using FlashAttention-2", flush=True)
        return False
    try:
        import sageattention  # noqa: F401
        print("[InfiniteTalkEngine] Native SageAttention acceleration ENABLED!", flush=True)
        return True
    except Exception as e:
        print(f"[InfiniteTalkEngine] SageAttention unavailable ({e}), using FlashAttention-2", flush=True)
        return False


def prepare_image_aspect(src_path: str, dst_path: str, aspect_ratio: str = "9:16"):
    """Center-crop image cleanly to requested aspect ratio (9:16, 16:9, 1:1) if needed."""
    img = Image.open(src_path).convert("RGB")
    w, h = img.size
    ratios = {"9:16": 9.0 / 16.0, "16:9": 16.0 / 9.0, "1:1": 1.0}
    target_r = ratios.get(aspect_ratio)
    if target_r:
        cur_r = w / float(h)
        if abs(cur_r - target_r) > 0.05:
            if cur_r > target_r:
                new_w = int(round(h * target_r))
                left = (w - new_w) // 2
                img = img.crop((left, 0, left + new_w, h))
            else:
                new_h = int(round(w / target_r))
                top = max(0, int((h - new_h) * 0.25))  # keep head/face near upper third
                img = img.crop((0, top, w, top + new_h))
    img.save(dst_path, quality=95)
    return img.size


def prepare_audio(src_path: str, wav_16k_path: str, aac_clean_path: str, duration_sec: Optional[float] = None) -> float:
    """Convert any audio format to 16kHz mono WAV (loudness-normalized) + high-quality audio for final mux."""
    cmd = ["ffmpeg", "-y", "-i", src_path]
    if duration_sec is not None and duration_sec > 0:
        cmd += ["-t", f"{duration_sec:.3f}"]
    cmd += ["-ar", "16000", "-ac", "1", wav_16k_path]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # High-quality trimmed audio for final video muxing
    cmd2 = ["ffmpeg", "-y", "-i", src_path]
    if duration_sec is not None and duration_sec > 0:
        cmd2 += ["-t", f"{duration_sec:.3f}"]
    cmd2 += ["-c:a", "aac", "-b:a", "192k", aac_clean_path]
    subprocess.run(cmd2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Loudness normalization (-23 LUFS) on 16kHz WAV for crisp lip-sync
    audio, sr = librosa.load(wav_16k_path, sr=16000)
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)
    if np.isfinite(loudness) and abs(loudness) < 100:
        audio = pyln.normalize.loudness(audio, loudness, -23.0)
    sf.write(wav_16k_path, audio, sr)
    return float(len(audio)) / float(sr)


class InfiniteTalkEngine:
    def __init__(
        self,
        weights_root: str = "/workspace/InfiniteTalk/weights",
        use_fp8: Optional[bool] = None,
    ):
        self.weights_root = Path(weights_root)
        self.ckpt_dir = str(self.weights_root / "Wan2.1-I2V-14B-480P")
        self.wav2vec_dir = str(self.weights_root / "chinese-wav2vec2-base")
        self.infinitetalk_dir = str(self.weights_root / "InfiniteTalk/single/infinitetalk.safetensors")
        self.quant_dir = str(self.weights_root / "InfiniteTalk/quant_models/infinitetalk_single_fp8.safetensors")
        self.lora_dir = str(self.weights_root / "Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank32.safetensors")

        if use_fp8 is None:
            # Default to native full BF16 (0) for 100% photorealistic 4-step LightX2V sharpness
            use_fp8 = os.environ.get("USE_FP8", "0") == "1"
        self.use_fp8 = use_fp8
        self.sage_enabled = False
        self._lock = threading.Lock()
        self._loaded = False
        self._prompt_cache: dict = {}

        self.wan_i2v = None
        self.wav2vec_fe = None
        self.audio_encoder = None

    def load(self):
        if self._loaded:
            return
        t0 = time.time()
        patch_infinitetalk_compat()
        self.sage_enabled = check_sageattention_available()

        import wan
        from wan.configs import WAN_CONFIGS
        from transformers import Wav2Vec2FeatureExtractor
        from src.audio_analysis.wav2vec2 import Wav2Vec2Model

        cfg = WAN_CONFIGS["infinitetalk-14B"]
        print(f"[InfiniteTalkEngine] Loading InfiniteTalk 14B + LightX2V (use_fp8={self.use_fp8})...", flush=True)

        self.wav2vec_fe = Wav2Vec2FeatureExtractor.from_pretrained(self.wav2vec_dir, local_files_only=True)
        self.audio_encoder = Wav2Vec2Model.from_pretrained(self.wav2vec_dir, local_files_only=True).to("cpu")
        self.audio_encoder.feature_extractor._freeze_parameters()

        # Check VRAM to decide whether FP8 / persistent params are needed
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
        quant_mode = "fp8" if (self.use_fp8 and os.path.exists(self.quant_dir)) else None
        q_dir = self.quant_dir if quant_mode else None

        # Note: InfiniteTalk's optimum-quanto FP8 checkpoint can optionally be used with LoRA;
        # if LoRA application on FP8 QLinear raises, automatically fall back cleanly to BF16+VRAM mgmt.
        try:
            self.wan_i2v = wan.InfiniteTalkPipeline(
                config=cfg,
                checkpoint_dir=self.ckpt_dir,
                quant_dir=q_dir,
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_usp=False,
                t5_cpu=False,
                lora_dir=[self.lora_dir],
                lora_scales=[1.0],
                quant=quant_mode,
                dit_path=None,
                infinitetalk_dir=self.infinitetalk_dir,
            )
        except Exception as e:
            if quant_mode is not None:
                print(f"[InfiniteTalkEngine] FP8+LoRA load fallback to BF16 ({e})", flush=True)
                self.use_fp8 = False
                self.wan_i2v = wan.InfiniteTalkPipeline(
                    config=cfg,
                    checkpoint_dir=self.ckpt_dir,
                    quant_dir=None,
                    device_id=0,
                    rank=0,
                    t5_fsdp=False,
                    dit_fsdp=False,
                    use_usp=False,
                    t5_cpu=False,
                    lora_dir=[self.lora_dir],
                    lora_scales=[1.0],
                    quant=None,
                    dit_path=None,
                    infinitetalk_dir=self.infinitetalk_dir,
                )
            else:
                raise

        # When quant="fp8", InfiniteTalkPipeline skips WanLoraWrapper — merge LightX2V LoRA directly into QLinear FP8 weights!
        if self.use_fp8 and quant_mode == "fp8" and os.path.exists(self.lora_dir):
            apply_lora_to_fp8_model(self.wan_i2v.model, self.lora_dir, alpha=1.0, device="cuda")

        # Enable VRAM management only if GPU has <= 34 GB (e.g. RTX 4090 24GB or RTX 5090 32GB in BF16)
        if not self.use_fp8 and vram_gb < 40:
            keep_params = 11_000_000_000 if vram_gb >= 30 else 6_000_000_000
            self.wan_i2v.vram_management = True
            self.wan_i2v.enable_vram_management(num_persistent_param_in_dit=keep_params)
            print(f"[InfiniteTalkEngine] Enabled VRAM management (keep={keep_params/1e9:.1f}B params on {vram_gb:.1f}GB GPU)", flush=True)
        elif self.use_fp8 and vram_gb < 28:
            # On 24GB GPUs (RTX 4090) with FP8 (~19.5GB weights), keep 8B params persistent on GPU (~12GB) and stream rest!
            keep_fp8 = int(os.environ.get("FP8_PERSISTENT_PARAMS", "8000000000"))
            self.wan_i2v.vram_management = True
            self.wan_i2v.enable_vram_management(num_persistent_param_in_dit=keep_fp8)
            print(f"[InfiniteTalkEngine] Enabled FP8 VRAM management (keep={keep_fp8/1e9:.1f}B params) on {vram_gb:.1f}GB GPU", flush=True)

        # Wrap T5 text_encoder with in-memory CPU cache (skips 6-11GB T5 reload on repeated prompts!)
        orig_t5_call = self.wan_i2v.text_encoder.__call__

        def cached_t5_call(texts, device):
            key = tuple(texts)
            if key in self._prompt_cache:
                return [t.to(device) for t in self._prompt_cache[key]]
            res = orig_t5_call(texts, device)
            if len(self._prompt_cache) >= 32:
                self._prompt_cache.clear()
            self._prompt_cache[key] = [t.detach().cpu() for t in res]
            return res

        self.wan_i2v.text_encoder.__call__ = cached_t5_call

        self._loaded = True
        print(
            f"[InfiniteTalkEngine] Loaded in {time.time() - t0:.1f}s "
            f"(fp8={self.use_fp8}, sage={self.sage_enabled}, vram={vram_gb:.1f}GB)",
            flush=True,
        )

    def _extract_audio_embedding(self, wav_16k_path: str) -> torch.Tensor:
        speech_array, sr = librosa.load(wav_16k_path, sr=16000)
        audio_duration = len(speech_array) / 16000.0
        video_length = audio_duration * 25.0

        audio_feature = np.squeeze(self.wav2vec_fe(speech_array, sampling_rate=sr).input_values)
        audio_feature = torch.from_numpy(audio_feature).float().unsqueeze(0)

        with torch.no_grad():
            embeddings = self.audio_encoder(audio_feature, seq_len=int(video_length), output_hidden_states=True)
        audio_emb = torch.stack(embeddings.hidden_states[1:], dim=1).squeeze(0)
        from einops import rearrange
        audio_emb = rearrange(audio_emb, "b s d -> s b d").cpu().detach()
        return audio_emb

    def render(
        self,
        image_path: str,
        audio_path: str,
        output_path: str,
        prompt: str,
        duration_sec: Optional[float] = None,
        aspect_ratio: str = "9:16",
        upscale_1080p: bool = True,
        sample_steps: int = 4,
        seed: int = 42,
        size: str = "infinitetalk-480",
        sample_audio_guide_scale: float = 2.5,
        sample_text_guide_scale: float = 1.0,
        frame_num: int = 81,
    ) -> dict:
        self.load()
        with self._lock:
            t_start = time.time()
            from wan.configs import SIZE_CONFIGS
            from wan.utils.multitalk_utils import save_video_ffmpeg

            with tempfile.TemporaryDirectory() as tmpdir:
                prep_img = os.path.join(tmpdir, "avatar.jpg")
                wav_16k = os.path.join(tmpdir, "audio_16k.wav")
                aac_hq = os.path.join(tmpdir, "audio_hq.m4a")
                emb_pt = os.path.join(tmpdir, "audio_emb.pt")

                prepare_image_aspect(image_path, prep_img, aspect_ratio)
                actual_duration = prepare_audio(audio_path, wav_16k, aac_hq, duration_sec)

                audio_emb = self._extract_audio_embedding(wav_16k)
                torch.save(audio_emb, emb_pt)

                input_data = {
                    "prompt": prompt,
                    "cond_video": prep_img,
                    "cond_audio": {"person1": emb_pt},
                }

                from types import SimpleNamespace
                extra_args = SimpleNamespace(
                    use_teacache=False,
                    teacache_thresh=0.2,
                    use_apg=False,
                    apg_momentum=-0.75,
                    apg_norm_threshold=55,
                    size=size,
                )

                video = self.wan_i2v.generate_infinitetalk(
                    input_data,
                    size_buckget=size,
                    motion_frame=9,
                    frame_num=frame_num,
                    shift=2.0,
                    sampling_steps=sample_steps,
                    text_guide_scale=sample_text_guide_scale,
                    audio_guide_scale=sample_audio_guide_scale,
                    seed=int(seed),
                    offload_model=True,
                    max_frames_num=int(actual_duration * 25) + 25,
                    color_correction_strength=1.0,
                    extra_args=extra_args,
                )

                # Save raw video frames without re-encoding audio yet
                raw_prefix = os.path.join(tmpdir, "raw_out")
                save_video_ffmpeg(video, raw_prefix, [wav_16k], high_quality_save=False)
                raw_mp4 = raw_prefix + ".mp4"

                # Clean 1080p upscale + anti-AI polish + original crisp 192k AAC audio mux
                vf = []
                out_res = "448x832"
                if upscale_1080p:
                    if aspect_ratio == "9:16":
                        out_w, out_h = 1080, 1920
                    elif aspect_ratio == "16:9":
                        out_w, out_h = 1920, 1080
                    else:
                        out_w, out_h = 1080, 1080
                    out_res = f"{out_w}x{out_h}"
                    vf = [
                        f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=lanczos",
                        f"crop={out_w}:{out_h}",
                        "unsharp=5:5:0.45:5:5:0.0",
                        "noise=alls=2:allf=t",
                    ]

                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                cmd = [
                    "ffmpeg", "-y",
                    "-i", raw_mp4,
                    "-i", aac_hq,
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                ]
                if vf:
                    cmd += ["-vf", ",".join(vf)]
                cmd += [
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-crf", "17",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "copy",
                    "-shortest",
                    "-movflags", "+faststart",
                    output_path,
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                del video
                gc.collect()
                torch.cuda.empty_cache()

            elapsed = time.time() - t_start
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            return {
                "output_path": output_path,
                "gpu_seconds": round(elapsed, 2),
                "video_duration_sec": round(actual_duration, 2),
                "output_resolution": out_res,
                "worker_gpu": gpu_name,
                "use_fp8": self.use_fp8,
                "sage_enabled": self.sage_enabled,
                "steps": sample_steps,
                "seed": seed,
            }
