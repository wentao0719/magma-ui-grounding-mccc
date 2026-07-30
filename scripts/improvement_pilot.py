"""Pilot the Zoom-and-Verify improvement on three known failure cases."""

from __future__ import annotations

import json
import math
import time

import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from blur_sweep import make_blurred_case
from ui_pilot import (
    CASES,
    DATA_DIR,
    RESULTS_DIR,
    ROOT,
    load_font,
    load_model,
    make_case,
)


MAX_CANDIDATES_PER_PANEL = 15


def make_candidate_panels(item: dict) -> list[str]:
    source = Image.open(ROOT / item["image"]).convert("RGB")
    candidates = item["candidates"]
    panel_paths = []

    for panel_index, start in enumerate(
        range(0, len(candidates), MAX_CANDIDATES_PER_PANEL),
        start=1,
    ):
        subset = candidates[start : start + MAX_CANDIDATES_PER_PANEL]
        columns = 3
        rows = math.ceil(len(subset) / columns)
        width, height = 1024, 768
        margin, gap, header = 24, 14, 60
        cell_width = (width - 2 * margin - (columns - 1) * gap) // columns
        cell_height = (
            height - header - margin - (rows - 1) * gap
        ) // rows

        panel = Image.new("RGB", (width, height), "#F6F7F9")
        draw = ImageDraw.Draw(panel)
        draw.text(
            (margin, 16),
            f"Enlarged candidates - panel {panel_index}",
            font=load_font(25, bold=True),
            fill="#20242A",
        )

        for local_index, candidate in enumerate(subset):
            row, column = divmod(local_index, columns)
            x1 = margin + column * (cell_width + gap)
            y1 = header + row * (cell_height + gap)
            x2 = x1 + cell_width
            y2 = y1 + cell_height

            draw.rounded_rectangle(
                (x1, y1, x2, y2),
                radius=8,
                fill="white",
                outline="#98A1AB",
                width=2,
            )

            crop = source.crop(tuple(candidate["bbox"]))
            crop = ImageOps.autocontrast(crop)
            crop = ImageEnhance.Contrast(crop).enhance(1.35)
            available_width = cell_width - 20
            available_height = cell_height - 36
            scale = min(
                available_width / crop.width,
                available_height / crop.height,
            )
            resized = crop.resize(
                (
                    max(1, round(crop.width * scale)),
                    max(1, round(crop.height * scale)),
                ),
                Image.Resampling.LANCZOS,
            )
            resized = resized.filter(
                ImageFilter.UnsharpMask(radius=1.5, percent=180, threshold=2)
            )
            paste_x = x1 + (cell_width - resized.width) // 2
            paste_y = y1 + 28 + (available_height - resized.height) // 2
            panel.paste(resized, (paste_x, paste_y))

            mark_text = f"Mark {candidate['mark_id']}"
            draw.rounded_rectangle(
                (x1 + 7, y1 + 5, x1 + 92, y1 + 29),
                radius=5,
                fill="#D62828",
            )
            draw.text(
                (x1 + 14, y1 + 8),
                mark_text,
                font=load_font(13, bold=True),
                fill="white",
            )

        panel_path = (
            DATA_DIR / f"{item['name']}_zoom_panel_{panel_index}.png"
        )
        panel.save(panel_path)
        panel_paths.append(str(panel_path.relative_to(ROOT)))

    return panel_paths


def infer_zoom_and_verify(
    model,
    processor,
    item: dict,
    panel_paths: list[str],
) -> tuple[str, float]:
    image_paths = [item["image"], *panel_paths]
    images = [Image.open(ROOT / path).convert("RGB") for path in image_paths]
    placeholders = "\n".join(
        "<image_start><image><image_end>" for _ in images
    )
    user_prompt = (
        f"{placeholders}\n"
        "The first image is the original interface. The following images are "
        "enlarged and enhanced views of every candidate element, using the "
        "same red mark numbers. "
        f'The requested action is to "{item["instruction"]}". '
        "Match the visible label exactly; reject candidates whose labels "
        "contain additional words. Return the coordinate in the original "
        "interface and the corresponding mark index."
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
    inputs = processor(images=images, texts=prompt, return_tensors="pt")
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
            max_new_tokens=128,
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
    cases = [
        make_case(crowded_config),
        make_blurred_case(radius=2, target_mark=6),
        make_blurred_case(radius=3, target_mark=10),
    ]
    for item in cases:
        item["panel_images"] = make_candidate_panels(item)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print("Loading cached Magma-8B in 4-bit...")
    model, processor = load_model()

    results = []
    for item in cases:
        try:
            response, elapsed = infer_zoom_and_verify(
                model,
                processor,
                item,
                item["panel_images"],
            )
            error = None
        except torch.cuda.OutOfMemoryError as exc:
            response = ""
            elapsed = 0.0
            error = f"CUDA OOM: {exc}"
            torch.cuda.empty_cache()

        result = {
            "case": item["name"],
            "method": "zoom_and_verify",
            "target_mark": item["target_mark"],
            "target_bbox": item["target_bbox"],
            "panel_images": item["panel_images"],
            "response": response,
            "inference_seconds": round(elapsed, 3),
            "error": error,
        }
        results.append(result)
        print(
            f"{item['name']}: target={item['target_mark']} "
            f"time={elapsed:.2f}s response={response!r} error={error!r}"
        )

    output_path = RESULTS_DIR / "improvement_pilot_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results: {output_path}")
    print(
        "Peak GPU memory GiB:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    )


if __name__ == "__main__":
    main()
