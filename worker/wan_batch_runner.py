from __future__ import annotations

"""
Persistent single-GPU batch runner for official Wan2.1 T2V-1.3B (`Wan-Video/Wan2.1`).

Speed upgrades over calling `generate.py` once per shot:
1. Loads T5-XXL + VAE + WanModel (1.3B) ONLY ONCE per GPU worker instead of ~2.5 min per shot.
2. Uses native FP16 Tensor Cores on Turing GPUs (Kaggle Tesla T4, sm_75) instead of slow
   software-emulated bfloat16 (leaves complex/float32 RoPE buffers untouched for stability).
3. Pins WanModel on GPU VRAM (`offload_model=False`) while keeping T5 on CPU (`t5_cpu=True`),
   eliminating repeated CPU<->GPU PCIe transfers.
4. Supports native `n_prompt` negative prompting directly via `WanT2V.generate()`.
"""

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


def _cast_bfloat16_to_fp16(module: Any, torch_mod: Any) -> int:
    converted = 0
    for param in module.parameters():
        if param.dtype == torch_mod.bfloat16:
            param.data = param.data.to(torch_mod.float16)
            converted += 1
    for buf in module.buffers():
        if buf.dtype == torch_mod.bfloat16:
            buf.data = buf.data.to(torch_mod.float16)
            converted += 1
    return converted


def _enable_t4_fast_fp16(pipeline: Any, cfg: Any, torch_mod: Any, enable_fp16: bool) -> bool:
    if not torch_mod.cuda.is_available():
        return False
    major, minor = torch_mod.cuda.get_device_capability(0)
    torch_mod.backends.cudnn.benchmark = True
    try:
        torch_mod.set_float32_matmul_precision("high")
    except Exception:
        pass

    should_cast = enable_fp16 and major < 8
    if not should_cast:
        print(f"[WanBatch] GPU cap=({major},{minor}) | keeping default dtype", flush=True)
        return False

    model = getattr(pipeline, "model", None)
    converted = 0
    if model is not None:
        converted = _cast_bfloat16_to_fp16(model, torch_mod)
    if hasattr(pipeline, "param_dtype"):
        pipeline.param_dtype = torch_mod.float16
    if hasattr(cfg, "param_dtype"):
        cfg.param_dtype = torch_mod.float16

    # Also cast VAE bf16 weights to fp16 only if present inside pipeline.vae.model
    vae = getattr(pipeline, "vae", None)
    vae_model = getattr(vae, "model", None) if vae is not None else None
    vae_converted = _cast_bfloat16_to_fp16(vae_model, torch_mod) if vae_model is not None else 0
    if vae is not None and hasattr(vae, "dtype") and vae.dtype == torch_mod.bfloat16:
        vae.dtype = torch_mod.float16

    print(
        f"[WanBatch] T4 FP16 Tensor Core mode enabled! cap=({major},{minor}) "
        f"converted_dit={converted} converted_vae={vae_converted}",
        flush=True,
    )
    return True


def _build_generate_kwargs(
    generate_fn: Any,
    *,
    size: tuple[int, int],
    frame_num: int,
    shift: float,
    sample_solver: str,
    sampling_steps: int,
    guide_scale: float,
    n_prompt: str,
    seed: int,
    offload_model: bool,
) -> Dict[str, Any]:
    sig = inspect.signature(generate_fn)
    supported = set(sig.parameters.keys())
    candidates: Dict[str, Any] = {
        "size": size,
        "frame_num": frame_num,
        "shift": shift,
        "sample_solver": sample_solver,
        "sampling_steps": sampling_steps,
        "guide_scale": guide_scale,
        "n_prompt": n_prompt,
        "seed": seed,
        "offload_model": offload_model,
    }
    return {k: v for k, v in candidates.items() if k in supported}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Warm persistent Wan2.1 T2V-1.3B batch runner")
    parser.add_argument("--repo_dir", required=True)
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--manifest", required=True, help="Path to JSON list of shot jobs")
    parser.add_argument("--offload_model", default="false")
    parser.add_argument("--t5_cpu", action="store_true")
    parser.add_argument("--force_fp16", default="true")
    parser.add_argument("--sample_solver", default="unipc")
    parser.add_argument("--sample_shift", type=float, default=8.0)
    parser.add_argument("--guide_scale", type=float, default=6.0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    repo_dir = str(Path(args.repo_dir).resolve())
    ckpt_dir = str(Path(args.ckpt_dir).resolve())
    manifest_path = Path(args.manifest).resolve()
    jobs: List[Dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not jobs:
        print("[WanBatch] Empty manifest, nothing to render.", flush=True)
        return 0

    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    os.chdir(repo_dir)

    import torch  # type: ignore
    import wan  # type: ignore
    from wan.configs import WAN_CONFIGS  # type: ignore
    from wan.utils.utils import cache_video  # type: ignore

    offload_model = str(args.offload_model).strip().lower() in ("true", "1", "yes", "on")
    force_fp16 = str(args.force_fp16).strip().lower() not in ("false", "0", "no", "off")
    cfg = WAN_CONFIGS["t2v-1.3B"]

    init_started = time.monotonic()
    print(
        f"[WanBatch] Loading WanT2V ONCE for {len(jobs)} shots | "
        f"offload={offload_model} t5_cpu={args.t5_cpu} force_fp16={force_fp16}",
        flush=True,
    )
    init_kwargs: Dict[str, Any] = {
        "config": cfg,
        "checkpoint_dir": ckpt_dir,
        "device_id": 0,
        "rank": 0,
        "t5_cpu": bool(args.t5_cpu),
    }
    if "init_on_cpu" in inspect.signature(wan.WanT2V.__init__).parameters:
        init_kwargs["init_on_cpu"] = True if offload_model else False

    pipeline = wan.WanT2V(**init_kwargs)
    fp16_active = _enable_t4_fast_fp16(pipeline, cfg, torch, enable_fp16=force_fp16)
    print(f"[WanBatch] Pipeline ready in {time.monotonic() - init_started:.1f}s", flush=True)

    had_error = False
    for idx, job in enumerate(jobs):
        scene_id = str(job["scene_id"])
        prompt = str(job["prompt"])
        n_prompt = str(job.get("negative_prompt") or "")
        frame_num = int(job["frame_num"])
        sample_steps = int(job["sample_steps"])
        seed = int(job.get("seed", 42 + idx * 17))
        output_path = Path(job["output_path"]).resolve()
        part_path = output_path.with_suffix(".part.mp4")
        part_path.unlink(missing_ok=True)
        size_str = str(job.get("size") or "832*480")
        w, h = [int(p) for p in size_str.split("*", 1)]

        print(
            f"[WanBatch] START {scene_id} ({idx + 1}/{len(jobs)}) | "
            f"steps={sample_steps} frames={frame_num} seed={seed} fp16={fp16_active}",
            flush=True,
        )
        print(f"[WanBatch] PROMPT {scene_id}: {prompt}", flush=True)
        t0 = time.monotonic()

        gen_kwargs = _build_generate_kwargs(
            pipeline.generate,
            size=(w, h),
            frame_num=frame_num,
            shift=float(args.sample_shift),
            sample_solver=str(args.sample_solver),
            sampling_steps=sample_steps,
            guide_scale=float(args.guide_scale),
            n_prompt=n_prompt,
            seed=seed,
            offload_model=offload_model,
        )
        with torch.inference_mode():
            if fp16_active:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    video = pipeline.generate(prompt, **gen_kwargs)
            else:
                video = pipeline.generate(prompt, **gen_kwargs)

        if video is None or not torch.isfinite(video).all():
            print(f"[WanBatch] FAIL {scene_id}: non-finite video tensor (fp16={fp16_active})", flush=True)
            had_error = True
            continue

        cache_video(
            tensor=video[None],
            save_file=str(part_path),
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )
        del video
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not part_path.is_file() or part_path.stat().st_size < 1024:
            part_path.unlink(missing_ok=True)
            print(f"[WanBatch] FAIL {scene_id}: output clip missing or empty", flush=True)
            had_error = True
            continue

        os.replace(part_path, output_path)
        print(
            f"[WanBatch] SCENE_DONE {scene_id} {time.monotonic() - t0:.1f}s {output_path.stat().st_size}B",
            flush=True,
        )

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
