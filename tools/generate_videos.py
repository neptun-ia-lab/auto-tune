import argparse
import gc
import glob
import os
import sys

import shutil
import torch
from PIL import Image
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import load_yaml


def load_model(models_dir):
    from mmgp import offload, profile_type
    from shared.utils import files_locator as fl
    from models.ltx2.ltx2_handler import family_handler

    fl.set_checkpoints_paths([models_dir, os.path.join(models_dir, "ckpts"), "."])

    base_model_type = "ltx2_22B"
    model_def = {"ltx2_pipeline": "distilled"}
    model_def.update(family_handler.query_model_def(base_model_type, model_def))

    gemma_folder = os.path.join(models_dir, "gemma-3-12b-it-qat-q4_0-unquantized")
    gemma_files = sorted(glob.glob(os.path.join(gemma_folder, "*quanto*.safetensors")))
    if not gemma_files:
        raise FileNotFoundError(f"No quanto .safetensors found in {gemma_folder}")
    text_encoder_file = gemma_files[0]

    transformer_path = os.path.join(
        models_dir, "ltx-2.3-22b-distilled_diffusion_model_quanto_int8.safetensors"
    )
    if not os.path.isfile(transformer_path):
        raise FileNotFoundError(f"Transformer not found at {transformer_path}")

    ltx2_model, pipe = family_handler.load_model(
        model_filename=transformer_path,
        model_type="ltx2_22B_distilled",
        base_model_type=base_model_type,
        model_def=model_def,
        dtype=torch.bfloat16,
        VAE_dtype=torch.float32,
        text_encoder_filename=text_encoder_file,
    )

    offload.profile(
        pipe,
        profile_no=profile_type.LowRAM_LowVRAM,
        quantizeTransformer=False,
        convertWeightsFloatTo=torch.bfloat16,
        budgets={
            "transformer": 7000,
            "text_encoder": 1500,
            "vae": 2500,
            "spatial_upsampler": 1500,
            "video_encoder": 1500,
            "*": 500,
        },
    )
    offload.shared_state["_attention"] = "sdpa"
    return ltx2_model


def get_vae_tile_size():
    vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024**2)
    return 256 if vram_mb < 16000 else 512


@torch.inference_mode()
def generate_video(
    model,
    prompt: str,
    video_output_path: str,
    seed: int,
    fps: float,
    num_frames: int,
    width: int,
    height: int,
    image_start: Optional[str] = None,
    negative_prompt: Optional[str] = None,
):
    gen_kwargs = dict(
        input_prompt=prompt,
        n_prompt=negative_prompt,
        image_start=Image.open(image_start).convert("RGB") if image_start else None,
        image_end=None,
        height=height,
        width=width,
        frame_num=num_frames,
        fps=fps,
        seed=seed,
        VAE_tile_size=get_vae_tile_size(),
        enhance_prompt=True,
        input_video_strength=1.0,
    )

    result = model.generate(**gen_kwargs)

    from shared.utils.audio_video import save_video

    video_tensor = (
        result.get("x")
        if isinstance(result, dict)
        else (result[0] if isinstance(result, tuple) else result)
    )
    video_for_save = video_tensor.cpu().unsqueeze(0).float() / 127.5 - 1.0
    save_video(
        tensor=video_for_save,
        save_file=video_output_path,
        fps=fps,
        normalize=True,
        value_range=(-1, 1),
    )

    del video_tensor, video_for_save
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Saved: {video_output_path} (seed={seed})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data/dataset_videos")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    # Resolve user-facing paths before changing directory
    args.out_dir = os.path.abspath(args.out_dir)
    raw_img_path = cfg["synthesis"]["mot"]["start_image_path"]
    start_image_path = os.path.abspath(raw_img_path) if raw_img_path else None

    wan2gp_dir = os.path.abspath(cfg["synthesis"]["mot"]["wan2gp_dir"])
    if wan2gp_dir not in sys.path:
        sys.path.insert(0, wan2gp_dir)

    os.chdir(wan2gp_dir)

    prompt = cfg["synthesis"]["mot"]["prompt"]
    target_fps = cfg["synthesis"]["mot"]["fps"]
    length_seconds = cfg["synthesis"]["mot"]["video_length_seconds"]
    target_frames = int(target_fps * length_seconds) + 1
    width, height = cfg["synthesis"]["mot"]["video_resolution"]
    num_samples = cfg["synthesis"]["dataset"]["n_train"]

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(cfg["synthesis"]["mot"]["models_dir"])

    for sample_idx in range(num_samples):
        generate_video(
            model,
            prompt=prompt,
            negative_prompt=cfg["synthesis"]["mot"].get("negative_prompt", None),
            video_output_path=f"{args.out_dir}/video_seed{args.seed}_{sample_idx}.mp4",
            seed=args.seed + sample_idx,
            fps=target_fps,
            num_frames=target_frames,
            width=width,
            height=height,
            image_start=start_image_path,
        )
