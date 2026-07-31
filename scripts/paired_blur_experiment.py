"""Run a paired clean-versus-blur supplement for the Magma experiment.

The existing eight clean control images and their saved inference results are
reused. Each control image is copied and blurred without changing its layout,
target position, candidate boxes, or mark IDs. Only the eight new blurred
images require Magma inference.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageFilter

from formal_experiment import evaluate_response
from ui_pilot import ROOT, infer, load_model


FORMAL_CASES_PATH = ROOT / "data" / "formal" / "cases.json"
FORMAL_RESULTS_PATH = ROOT / "results" / "formal" / "results.json"
PAIRED_DATA_DIR = ROOT / "data" / "paired_blur"
PAIRED_RESULTS_DIR = ROOT / "results" / "paired_blur"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_controls() -> tuple[list[dict], dict[str, dict]]:
    formal_cases = json.loads(FORMAL_CASES_PATH.read_text(encoding="utf-8"))
    formal_results = json.loads(FORMAL_RESULTS_PATH.read_text(encoding="utf-8"))

    controls = sorted(
        (item for item in formal_cases if item["condition"] == "control"),
        key=lambda item: item["name"],
    )
    control_results = {
        row["case"]: row
        for row in formal_results
        if row["condition"] == "control"
    }

    if len(controls) != 8:
        raise RuntimeError(f"Expected 8 control cases, found {len(controls)}")
    missing = [item["name"] for item in controls if item["name"] not in control_results]
    if missing:
        raise RuntimeError(f"Missing saved control results: {missing}")
    return controls, control_results


def make_paired_blur_cases(controls: list[dict]) -> list[dict]:
    PAIRED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    paired_cases = []

    for index, control in enumerate(controls):
        blur_radius = 2 if index % 2 == 0 else 3
        name = f"paired_blur_{index:02d}"
        destination = PAIRED_DATA_DIR / f"{name}.png"

        image = Image.open(ROOT / control["image"]).convert("RGB")
        image.filter(ImageFilter.GaussianBlur(radius=blur_radius)).save(destination)

        item = dict(control)
        item.update(
            {
                "name": name,
                "image": str(destination.relative_to(ROOT)),
                "condition": "paired_blur",
                "blur_radius": blur_radius,
                "paired_clean_case": control["name"],
            }
        )
        paired_cases.append(item)

    (PAIRED_DATA_DIR / "cases.json").write_text(
        json.dumps(paired_cases, indent=2),
        encoding="utf-8",
    )
    return paired_cases


def metrics(rows: list[dict], prefix: str = "") -> dict:
    count = len(rows)
    return {
        "n": count,
        "mark_accuracy": sum(row[f"{prefix}mark_correct"] for row in rows) / count,
        "coordinate_accuracy": (
            sum(row[f"{prefix}coordinate_correct"] for row in rows) / count
        ),
        "baseline_accuracy": (
            sum(row[f"{prefix}baseline_success"] for row in rows) / count
        ),
        "mccc_accuracy": (
            sum(row[f"{prefix}improved_success"] for row in rows) / count
        ),
    }


def summarize(rows: list[dict]) -> dict:
    return {
        "design": (
            "Eight paired comparisons; each blurred image differs from its "
            "saved clean control only by Gaussian blur."
        ),
        "n_pairs": len(rows),
        "clean": metrics(rows, prefix="clean_"),
        "paired_blur": metrics(rows),
        "paired_transitions": {
            "baseline_clean_success_to_blur_failure": sum(
                row["clean_baseline_success"] and not row["baseline_success"]
                for row in rows
            ),
            "baseline_clean_failure_to_blur_success": sum(
                not row["clean_baseline_success"] and row["baseline_success"]
                for row in rows
            ),
            "mccc_clean_success_to_blur_failure": sum(
                row["clean_improved_success"] and not row["improved_success"]
                for row in rows
            ),
            "mccc_clean_failure_to_blur_success": sum(
                not row["clean_improved_success"] and row["improved_success"]
                for row in rows
            ),
        },
        "blur_conflicts": sum(row["mark_coordinate_conflict"] for row in rows),
        "blur_cases_corrected_by_mccc": sum(
            row["corrected_by_mccc"] for row in rows
        ),
        "mean_blur_inference_seconds": (
            sum(row["inference_seconds"] for row in rows) / len(rows)
        ),
    }


def main() -> None:
    torch.manual_seed(0)
    controls, control_results = load_controls()
    paired_cases = make_paired_blur_cases(controls)
    PAIRED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print("Loading cached Magma-8B in 4-bit...")
    model, processor = load_model()

    rows = []
    for item in paired_cases:
        response, elapsed = infer(model, processor, item)
        evaluation = evaluate_response(item, response)
        clean = control_results[item["paired_clean_case"]]
        row = {
            "case": item["name"],
            "paired_clean_case": item["paired_clean_case"],
            "condition": item["condition"],
            "blur_radius": item["blur_radius"],
            "target_mark": item["target_mark"],
            "response": response,
            "inference_seconds": round(elapsed, 3),
            "clean_mark_correct": clean["mark_correct"],
            "clean_coordinate_correct": clean["coordinate_correct"],
            "clean_baseline_success": clean["baseline_success"],
            "clean_improved_success": clean["improved_success"],
            **evaluation,
        }
        rows.append(row)
        print(
            f"{item['name']}: pair={item['paired_clean_case']} "
            f"radius={item['blur_radius']} target={item['target_mark']} "
            f"baseline={evaluation['baseline_selection']} "
            f"mccc={evaluation['improved_selection']} "
            f"base_ok={evaluation['baseline_success']} "
            f"mccc_ok={evaluation['improved_success']} "
            f"response={response!r}"
        )

    summary = summarize(rows)
    print("PAIRED SUMMARY")
    print(json.dumps(summary, indent=2))

    (PAIRED_RESULTS_DIR / "results.json").write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8",
    )
    (PAIRED_RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    write_csv(PAIRED_RESULTS_DIR / "results.csv", rows)
    print(f"Saved paired results: {PAIRED_RESULTS_DIR}")
    print(
        "Peak GPU memory GiB:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    )


if __name__ == "__main__":
    main()
