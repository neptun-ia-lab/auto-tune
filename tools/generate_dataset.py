"""
Generate a synthetic object detection dataset using Stable Diffusion inpainting.

For each image:
  1. Pick a background from data/backgrounds/
  2. Sample a placement region (x, y, w, h) from config
  3. Run SD inpainting to place the object naturally into the region
  3a. Some magic to find the bounding box!
  4. Write YOLO-format label (.txt)

The bounding box annotation is the inpainting region itself, so labels are
always accurate regardless of how the diffusion model renders the object.

Usage:
    python tools/generate_dataset.py --config config.yaml --seed 42
"""

import argparse
import random
import shutil
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter

from transformers import SamModel, SamProcessor

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import load_yaml


def load_pipeline(model_id: str):
    """Load SD inpainting pipeline once and return it."""
    import torch
    from diffusers import AutoPipelineForInpainting

    pipe = AutoPipelineForInpainting.from_pretrained(
        model_id, torch_dtype=torch.float16, variant="fp16"
    )
    pipe.enable_model_cpu_offload()

    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_sam_pipeline(model_id: str):
    model = SamModel.from_pretrained(model_id).to("cuda")
    processor = SamProcessor.from_pretrained(model_id)
    return model, processor


def make_mask(
    img_w: int, img_h: int, x: int, y: int, w: int, h: int, blur: int
) -> Image.Image:
    """White rectangle on black background, optionally feathered."""
    mask = Image.new("L", (img_w, img_h), 0)
    for px in range(x, x + w):
        for py in range(y, y + h):
            mask.putpixel((px, py), 255)
    if blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=blur))
    return mask


def sample_placement(
    img_w: int, img_h: int, obj_w: int, obj_h: int, mode: str, margin: int = 256
) -> Tuple[int, int]:
    if mode == "center_biased":
        cx = random.gauss(img_w / 2, img_w / 6)
        cy = random.gauss(img_h / 2, img_h / 6)
        x = int(cx - obj_w / 2)
        y = int(cy - obj_h / 2)
    elif mode == "edge_avoid":
        x = random.randint(margin, max(margin + 1, img_w - obj_w - margin))
        y = random.randint(margin, max(margin + 1, img_h - obj_h - margin))
    else:  # uniform
        x = random.randint(0, max(0, img_w - obj_w))
        y = random.randint(0, max(0, img_h - obj_h))
    x = max(0, min(x, img_w - obj_w))
    y = max(0, min(y, img_h - obj_h))
    return x, y


def inpaint_small_region(
    pipeline,
    image,
    mask,
    x,
    y,
    w,
    h,
    target_size=1024,
    fix_color_shift=False,
    padding_factor=0.5,
    **kwargs,
) -> Tuple[
    Image.Image | None, Image.Image | None, Image.Image, Image.Image, Tuple[int, int]
]:
    # Add padding around the object region so SD has context,
    # but keep the object large relative to the crop
    pad = int(max(w, h) * padding_factor)

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(image.width, x + w + pad)
    y2 = min(image.height, y + h + pad)

    crop_w = x2 - x1
    crop_h = y2 - y1

    img_crop = image.crop((x1, y1, x2, y2))
    mask_crop = mask.crop((x1, y1, x2, y2))

    # Resize to target_size for SD, preserving aspect ratio
    img_crop_sd = img_crop.resize((target_size, target_size), Image.LANCZOS)
    mask_crop_sd = mask_crop.resize((target_size, target_size), Image.LANCZOS)

    result_sd = pipeline(image=img_crop_sd, mask_image=mask_crop_sd, **kwargs).images[0]

    if np.array(result_sd).max() == 0:
        return None, None, img_crop, mask_crop, (x1, y1)

    # Resize result back to original crop size
    result_crop = result_sd.resize((crop_w, crop_h), Image.LANCZOS)
    # Also return inpaint_crop at original scale for diff comparison
    inpaint_crop_orig = result_crop.crop((x - x1, y - y1, x - x1 + w, y - y1 + h))
    raw_crop_orig = img_crop.crop((x - x1, y - y1, x - x1 + w, y - y1 + h))
    mask_crop_orig = mask_crop.crop((x - x1, y - y1, x - x1 + w, y - y1 + h))

    if fix_color_shift:
        orig_arr = np.array(img_crop).astype(float)
        result_arr = np.array(result_crop).astype(float)
        mask_arr = np.array(mask_crop.convert("L")) > 127
        for c in range(3):
            bg_orig = orig_arr[..., c][~mask_arr]
            bg_result = result_arr[..., c][~mask_arr]
            if bg_orig.size > 0:
                shift = bg_orig.mean() - bg_result.mean()
                result_arr[..., c] = np.clip(result_arr[..., c] + shift, 0, 255)
        result_crop = Image.fromarray(result_arr.astype(np.uint8))

    result = image.copy()
    result.paste(result_crop, (x1, y1))

    return result, inpaint_crop_orig, raw_crop_orig, mask_crop_orig, (x, y)


def tight_bbox_from_diff(
    img_crop: Image.Image,
    result_crop: Image.Image,
    mask_crop: Image.Image,
    threshold: int = 15,
) -> Tuple[int, int, int, int] | None:
    orig = np.array(img_crop).astype(int)
    result = np.array(result_crop).astype(int)
    mask = np.array(mask_crop.convert("L")) > 127

    # Per-pixel max channel diff. We should likely use
    # a more sophisticated method from OpenCV.
    diff = np.abs(result - orig).max(axis=2)
    changed = diff > threshold
    changed &= mask

    rows = np.any(changed, axis=1)
    cols = np.any(changed, axis=0)
    if not rows.any():
        return None  # fallback to mask bbox

    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def build_split(
    split: str,
    n: int,
    bg_paths: list,
    cfg: dict,
    pipe,
    sam_model,
    sam_processor,
    out_dir: Path,
    seed: int,
    debug: bool = False,
):
    random.seed(seed)
    np.random.seed(seed)

    images_dir = out_dir / split / "images"
    labels_dir = out_dir / split / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    size_min, size_max = cfg["dataset"]["size_range"]
    count_lo, count_hi = cfg["dataset"]["count_per_image"]
    placement_mode = cfg["dataset"]["placement"]

    inp = cfg["inpainting"]
    objects = inp["objects"]
    prompt_template = inp["prompt_template"]
    negative_prompt = inp.get("negative_prompt", "")
    steps = inp.get("steps", 20)
    guidance_scale = inp.get("guidance_scale", 7.5)
    mask_blur = inp.get("mask_blur", 4)
    fix_color_shift = inp.get("fix_color_shift", False)
    bg_subtraction_threshold = inp.get("bg_subtraction_threshold", 140)

    for i in range(n):
        bg_path = random.choice(bg_paths)
        bg = Image.open(bg_path).convert("RGB")
        img_w, img_h = bg.size

        count = random.randint(count_lo, count_hi)
        yolo_lines = []
        current_bg = bg.copy()

        # This to loop is required to work until the required number of objects are successfully
        # inpainted, as inpainting can sometimes fail.
        obj_num = 0
        retry_count = 0
        while obj_num < count:
            obj_w = random.randint(size_min, size_max)
            obj_h = obj_w

            target_size = 1024
            placement_margin = target_size // 2

            x, y = sample_placement(
                img_w, img_h, obj_w, obj_h, placement_mode, margin=placement_margin
            )

            mask = make_mask(img_w, img_h, x, y, obj_w, obj_h, mask_blur)

            chosen_object = random.choice(objects)
            prompt = prompt_template.replace("{object}", chosen_object)

            import torch

            generator = torch.Generator("cuda").manual_seed(
                seed * 1000 + i + retry_count
            )
            result, inpaint_crop, raw_crop, mask_crop, crop_info = inpaint_small_region(
                pipe,
                current_bg,
                mask,
                x,
                y,
                obj_w,
                obj_h,
                target_size=target_size,
                fix_color_shift=fix_color_shift,
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )

            if result is None or inpaint_crop is None:
                print(
                    f"[warning] {split}_{i:05d} (object {obj_num}): inpainting failed (likely NSFW). Retrying ({retry_count})..."
                )
                retry_count += 1
                continue

            # Compute the smallest bounding box containing the generated object by
            # using background subtraction on the crop. This is more accurate than
            # using the original mask, since the inpainted object may not fill the
            # entire mask region.
            tight_bbox = tight_bbox_from_diff(
                raw_crop, inpaint_crop, mask_crop, threshold=bg_subtraction_threshold
            )

            # Use the full inpainted image as input to SAM. It will favour the largest
            # salient object, which should actualyl be the background.
            input_bbox = [[[0, 0, inpaint_crop.width, inpaint_crop.height]]]

            inputs = sam_processor(
                inpaint_crop, input_boxes=input_bbox, return_tensors="pt"
            ).to("cuda")
            with torch.no_grad():
                outputs = sam_model(**inputs)

            sam_masks = sam_processor.image_processor.post_process_masks(
                outputs.pred_masks.cpu(),
                inputs["original_sizes"].cpu(),
                inputs["reshaped_input_sizes"].cpu(),
            )
            sam_scores = outputs.iou_scores

            # Compute the bounding box with SAM by using the inverse of the detected mask,
            # since we're aiming to capture the background with this.
            best_mask_idx = sam_scores.argmax().item()
            sam_mask = sam_masks[0][0, best_mask_idx, :, :]
            # Invert the mask to get the object instead of the background.
            sam_mask = ~sam_mask
            # Get the nonzero items in the masks to compute the bounding box.
            ys, xs = sam_mask.cpu().numpy().nonzero()
            if xs.size == 0 or ys.size == 0:
                # This likely means Stable DIffusion failed to inpaint an object and all
                # we got was background!
                print(
                    f"[warning] {split}_{i:05d} (object {obj_num}): SAM failed to find any mask. Retrying ({retry_count})..."
                )
                retry_count += 1
                # TODO dump debug if that's the case!
                continue

            if tight_bbox is not None:
                # TEST - Override and use the better SAM derived bbox.
                one_shot_debug = False
                if xs.size == 0 or ys.size == 0:
                    # Inverted mask is empty (SAM covered the whole crop); keep original tight_bbox
                    one_shot_debug = True
                else:
                    sam_x1, sam_x2 = xs.min(), xs.max()
                    sam_y1, sam_y2 = ys.min(), ys.max()
                    tight_bbox = (sam_x1, sam_y1, sam_x2 - sam_x1, sam_y2 - sam_y1)
                # FINISH

                cx1, cy1 = crop_info
                x, y, w, h = tight_bbox

                final_bbox = (cx1 + x, cy1 + y, w, h)

                # YOLO (normalised cx, cy, w, h)
                cx = (final_bbox[0] + final_bbox[2] / 2) / img_w
                cy = (final_bbox[1] + final_bbox[3] / 2) / img_h
                nw = final_bbox[2] / img_w
                nh = final_bbox[3] / img_h
                yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

                # Debug: save intermediate results
                if debug or one_shot_debug:
                    debug_dir = (
                        out_dir
                        / "debug"
                        / f"{split}_{i:05d}_obj{obj_num}_xywh_{final_bbox[0]}_{final_bbox[1]}_{final_bbox[2]}_{final_bbox[3]}"
                    )
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    raw_crop.save(debug_dir / "raw_crop.png")
                    inpaint_crop.save(debug_dir / "inpaint_crop.png")
                    mask_crop.save(debug_dir / "mask_crop.png")
                    diff_img = Image.fromarray(
                        (
                            (np.array(inpaint_crop) - np.array(raw_crop)).max(axis=2)
                            > bg_subtraction_threshold
                        ).astype(np.uint8)
                        * 255
                    )
                    diff_img.save(debug_dir / "diff.png")
                    # Also save the inpainted crop with the bounding box drawn on it for visual verification.
                    inpaint_crop_with_box = inpaint_crop.copy()
                    draw = ImageDraw.Draw(inpaint_crop_with_box)
                    draw.rectangle([x, y, x + w, y + h], outline="red", width=2)
                    inpaint_crop_with_box.save(debug_dir / "inpaint_crop_box.png")
                    # Save image diff statistics as well.
                    with open(debug_dir / "diff_stats.txt", "w") as f:
                        f.write(
                            f"diff max: {np.abs(np.array(inpaint_crop) - np.array(raw_crop)).max()}\n"
                        )
                        f.write(
                            f"diff mean: {np.abs(np.array(inpaint_crop) - np.array(raw_crop)).mean()}\n"
                        )
                        f.write(f"mask mean: {np.array(mask_crop).mean()}\n")

                    if one_shot_debug:
                        # SAM failed, save all masks for debugging
                        for mi in range(sam_masks[0].shape[1]):
                            sam_mask_img = Image.fromarray(
                                sam_masks[0][0, mi, :, :].cpu().numpy().astype(np.uint8)
                                * 255
                            )
                            sam_mask_img.save(debug_dir / f"sam_mask_{mi}.png")
                    else:
                        # Save the SAM derived bbox and score.
                        # Only do that for the highest scoring mask.
                        best_mask_idx = sam_scores.argmax().item()
                        sam_mask = sam_masks[0][0, best_mask_idx, :, :]
                        # Invert the mask to get the object instead of the background.
                        # Use a tilde?
                        sam_mask = ~sam_mask
                        # Compute the bounding box
                        ys, xs = sam_mask.cpu().numpy().nonzero()
                        sam_x1, sam_x2 = xs.min(), xs.max()
                        sam_y1, sam_y2 = ys.min(), ys.max()
                        sam_bbox = (sam_x1, sam_y1, sam_x2 - sam_x1, sam_y2 - sam_y1)
                        inpainted_sam_bbox = inpaint_crop.copy()
                        draw = ImageDraw.Draw(inpainted_sam_bbox)
                        draw.rectangle(
                            [
                                sam_bbox[0],
                                sam_bbox[1],
                                sam_bbox[0] + sam_bbox[2],
                                sam_bbox[1] + sam_bbox[3],
                            ],
                            outline="blue",
                            width=2,
                        )
                        inpainted_sam_bbox.save(debug_dir / "inpaint_crop_sam_box.png")
                        sam_mask_img = Image.fromarray(
                            sam_mask.cpu().numpy().astype(np.uint8) * 255
                        )
                        sam_mask_img.save(debug_dir / "sam_mask.png")

                # We only update the current bg if we successfully detect changes,
                # as the inpainting can sometimes fail and produce an very similar image,
                # which would lead to incorrect labels.
                current_bg = result
                obj_num += 1
            else:
                print(
                    f"[warning] {split}_{i:05d} (object {obj_num}): no inpainting changes detected. Regenerating"
                )

        fname = f"{split}_{i:05d}.jpg"
        stem = f"{split}_{i:05d}"
        current_bg.save(images_dir / fname, quality=100)

        with open(labels_dir / f"{stem}.txt", "w") as lf:
            lf.write("\n".join(yolo_lines))

        if (i + 1) % 10 == 0:
            print(f"[generate] {split}: {i + 1}/{n}")

    # Generate a data.yaml file to support viz tools.
    data_yaml = {
        "train": str((out_dir / "train" / "images").resolve()),
        "val": str((out_dir / "val" / "images").resolve()),
        "nc": 1,
        "names": ["object"],
    }
    with open(out_dir / "dataset.yaml", "w") as f:
        yaml.dump(data_yaml, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data/dataset")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    bg_dir = Path("data/backgrounds")
    bg_paths = [
        p for p in bg_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not bg_paths:
        raise FileNotFoundError("No background images found in data/backgrounds/")

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    model_id = cfg["inpainting"].get(
        "model", "stable-diffusion-v1-5/stable-diffusion-inpainting"
    )
    print(f"[generate] Loading inpainting pipeline ({model_id})...")
    pipe = load_pipeline(model_id)
    sam_model, sam_processor = load_sam_pipeline("facebook/sam-vit-huge")

    for split, n_key, seed_offset in [
        ("train", "n_train", 0),
        ("val", "n_val", 1),
    ]:
        n = cfg["dataset"][n_key]
        print(f"[generate] Generating {n} {split} images via inpainting...")
        build_split(
            split,
            n,
            bg_paths,
            cfg,
            pipe,
            sam_model,
            sam_processor,
            out_dir,
            args.seed + seed_offset,
            args.debug,
        )
        print(f"[generate] {split}: {n} images done")


if __name__ == "__main__":
    main()
