"""Pilot a single-image enhancement and exact-label verification method."""

from __future__ import annotations

import json
import time

import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from blur_sweep import make_blurred_case
from ui_pilot import (
    CASES,
    DATA_DIR,
    RESULTS_DIR,
    ROOT,
    load_model,
    make_case,
)


def enhance_image(item: dict) -> dict:
    source = Image.open(ROOT / item["image"]).convert("RGB")
    enhanced = ImageOps.autocontrast(source, cutoff=0.5)
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.35)
    enhanced = enhanced.filter(
        ImageFilter.UnsharpMask(radius=1.6, percent=260, threshold=1)
    )
    output_path = DATA_DIR / f"{item['name']}_enhanced.png"
    enhanced.save(output_path)

    updated = dict(item)
    updated["image"] = str(output_path.relative_to(ROOT))
    return updated


def infer_exact_match(model, processor, item: dict) -> tuple[str, float]:
    image = Image.open(ROOT / item["image"]).convert("RGB")
    user_prompt = (
        "<image_start><image><image_end>\n"
        f'The requested action is to "{item["instruction"]}". '
        "Read the complete visible label of every candidate. A candidate is "
        "valid only if its full label exactly matches the requested label; "
        "reject labels with any additional prefix or suffix. "
        "Return exactly two fields in this order:\n"
        "Mark: <integer>\n"
        "Coordinate: (<normalized x>, <normalized y>)"
    )
    conversation = [
        {"role": "system", "content": "You are agent that can see, talk and act."},
        {"role": "user", "content": user_prompt},
    ]
    prompt = processor.tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(images=[image], texts=prompt, return_tensors="pt")
    inputs["pixel_values"] = inputs["pixel_values"].unsqueeze(0)
    inputs["image_sizes"] = inputs["image_sizes"].unsqueeze(0)
    inputs = {
        key: value.to(
            device=model.device,
            dtype=torch.float16 if value.dtype == torch.float32 else value.dtype,
        )
        for key, value in inputs.items()
    }

    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            num_beams=1,
            use_cache=True,
        )
    elapsed = time.perf_counter() - start
    output_ids = output_ids[:, inputs["input_ids"].shape[-1] :]
    response = processor.decode(output_ids[0], skip_special_tokens=True).strip()
    return response, elapsed


def main() -> None:
    torch.manual_seed(0)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    crowded_config = next(
        config for config in CASES if config["name"] == "crowded_similar"
    )
    original_cases = [
        make_case(crowded_config),
        make_blurred_case(radius=2, target_mark=6),
        make_blurred_case(radius=3, target_mark=10),
    ]
    cases = [enhance_image(item) for item in original_cases]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print("Loading cached Magma-8B in 4-bit...")
    model, processor = load_model()

    results = []
    for item in cases:
        response, elapsed = infer_exact_match(model, processor, item)
        result = {
            "case": item["name"],
            "method": "single_image_enhance_and_verify",
            "target_mark": item["target_mark"],
            "target_bbox": item["target_bbox"],
            "enhanced_image": item["image"],
            "response": response,
            "inference_seconds": round(elapsed, 3),
        }
        results.append(result)
        print(
            f"{item['name']}: target={item['target_mark']} "
            f"time={elapsed:.2f}s response={response!r}"
        )

    output_path = RESULTS_DIR / "single_image_improvement_pilot_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results: {output_path}")
    print(
        "Peak GPU memory GiB:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    )


if __name__ == "__main__":
    main()
