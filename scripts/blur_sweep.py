"""Calibrate a screenshot-blur failure threshold for Magma UI grounding."""

from __future__ import annotations

import json

import torch
from PIL import Image, ImageFilter

from ui_pilot import DATA_DIR, RESULTS_DIR, ROOT, infer, load_model, make_case


BASE_LABELS = [
    "Search",
    "Settings",
    "Upload",
    "Cancel",
    "Help",
    "Continue",
    "Back",
    "Save",
    "Preview",
    "Share",
    "Finish",
    "Download",
    "Open",
    "Close",
    "Edit",
]

BLUR_SETTINGS = [
    (0, 3),
    (1, 13),
    (2, 6),
    (3, 10),
    (4, 1),
    (6, 14),
]


def make_blurred_case(radius: int, target_mark: int) -> dict:
    labels = BASE_LABELS.copy()
    labels.insert(target_mark, "Submit")
    item = make_case(
        {
            "name": f"blur_r{radius}",
            "labels": labels,
            "target_mark": target_mark,
            "columns": 4,
            "button_size": (150, 34),
            "gap": (52, 34),
            "font_size": 14,
        }
    )
    image_path = ROOT / item["image"]
    image = Image.open(image_path).convert("RGB")
    if radius:
        image = image.filter(ImageFilter.GaussianBlur(radius=radius))
        image.save(image_path)
    item["blur_radius"] = radius
    return item


def main() -> None:
    torch.manual_seed(0)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cases = [
        make_blurred_case(radius, target_mark)
        for radius, target_mark in BLUR_SETTINGS
    ]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print("Loading cached Magma-8B in 4-bit...")
    model, processor = load_model()

    results = []
    for item in cases:
        response, elapsed = infer(model, processor, item)
        result = {
            "case": item["name"],
            "blur_radius": item["blur_radius"],
            "target_mark": item["target_mark"],
            "target_bbox": item["target_bbox"],
            "response": response,
            "inference_seconds": round(elapsed, 3),
        }
        results.append(result)
        print(
            f"{item['name']}: target={item['target_mark']} "
            f"time={elapsed:.2f}s response={response!r}"
        )

    output_path = RESULTS_DIR / "blur_sweep_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results: {output_path}")
    print(
        "Peak GPU memory GiB:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    )


if __name__ == "__main__":
    main()
