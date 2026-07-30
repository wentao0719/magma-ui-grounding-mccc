"""Calibrate the small-target failure threshold for the Magma UI experiment."""

from __future__ import annotations

import json

import torch

from ui_pilot import DATA_DIR, RESULTS_DIR, infer, load_model, make_case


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

SIZE_SETTINGS = [
    (28, 13),
    (22, 2),
    (18, 10),
    (14, 5),
]


def config_for(button_height: int, target_mark: int) -> dict:
    labels = BASE_LABELS.copy()
    labels.insert(target_mark, "Submit")
    return {
        "name": f"size_h{button_height}",
        "labels": labels,
        "target_mark": target_mark,
        "columns": 4,
        "button_size": (130, button_height),
        "gap": (62, 36),
        "font_size": max(6, round(button_height * 0.42)),
    }


def main() -> None:
    torch.manual_seed(0)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cases = [
        make_case(config_for(button_height, target_mark))
        for button_height, target_mark in SIZE_SETTINGS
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

    output_path = RESULTS_DIR / "size_sweep_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results: {output_path}")
    print(
        "Peak GPU memory GiB:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    )


if __name__ == "__main__":
    main()
