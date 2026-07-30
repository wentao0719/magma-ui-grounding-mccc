"""Run the formal Magma UI-grounding experiment and consistency correction.

The experiment uses 24 deterministic synthetic screenshots:
  - 8 clean controls
  - 8 moderately blurred screenshots
  - 8 crowded screenshots with semantically similar distractors

The improvement is Mark-Coordinate Consistency Correction (MCCC). The official
UI demo prioritizes a valid mark prediction over the coordinate. MCCC instead
uses the candidate containing the predicted coordinate when mark and coordinate
refer to different candidates.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageFilter

from ui_pilot import RESULTS_DIR, ROOT, infer, load_model, make_case


FORMAL_DATA_DIR = ROOT / "data" / "formal"
FORMAL_RESULTS_DIR = RESULTS_DIR / "formal"
CONTROL_TARGETS = [1, 3, 5, 7, 9, 11, 13, 15]
BLUR_TARGETS = [0, 2, 4, 6, 8, 10, 12, 14]
SEMANTIC_TARGETS = [2, 5, 8, 11, 14, 17, 20, 25]

STANDARD_LABELS = [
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

SEMANTIC_LABELS = [
    "Open",
    "Submit Form",
    "Save",
    "Send",
    "Cancel",
    "Upload",
    "Continue",
    "Confirm",
    "Resubmit",
    "Settings",
    "Search",
    "Submit Now",
    "Delete",
    "Share",
    "Refresh",
    "Sign In",
    "Apply",
    "Help",
    "Close",
    "Download",
    "Preview",
    "Back",
    "Next",
    "Accept",
    "Reject",
    "Edit",
    "Copy",
    "Archive",
    "Finish",
]

MARK_PATTERN = re.compile(r"\bMark\s*:\s*(\d+)", re.IGNORECASE)
COORDINATE_PATTERN = re.compile(
    r"\bCoordinate\s*:\s*\(\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*\)",
    re.IGNORECASE,
)


def labels_with_target(base_labels: list[str], target_mark: int) -> list[str]:
    labels = base_labels.copy()
    labels.insert(target_mark, "Submit")
    return labels


def relocate_to_formal_dir(item: dict) -> dict:
    source_path = ROOT / item["image"]
    destination = FORMAL_DATA_DIR / source_path.name
    shutil.copy2(source_path, destination)
    updated = dict(item)
    updated["image"] = str(destination.relative_to(ROOT))
    return updated


def make_standard_case(
    condition: str,
    index: int,
    target_mark: int,
    blur_radius: int = 0,
) -> dict:
    item = make_case(
        {
            "name": f"{condition}_{index:02d}",
            "labels": labels_with_target(STANDARD_LABELS, target_mark),
            "target_mark": target_mark,
            "columns": 4,
            "button_size": (150, 34),
            "gap": (52, 34),
            "font_size": 14,
        }
    )
    item = relocate_to_formal_dir(item)
    if blur_radius:
        image_path = ROOT / item["image"]
        image = Image.open(image_path).convert("RGB")
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        image.save(image_path)
    item["condition"] = condition
    item["blur_radius"] = blur_radius
    return item


def make_semantic_case(index: int, target_mark: int) -> dict:
    item = make_case(
        {
            "name": f"semantic_{index:02d}",
            "labels": labels_with_target(SEMANTIC_LABELS, target_mark),
            "target_mark": target_mark,
            "columns": 5,
            "button_size": (150, 48),
            "gap": (24, 30),
            "font_size": 15,
        }
    )
    item = relocate_to_formal_dir(item)
    item["condition"] = "semantic"
    item["blur_radius"] = 0
    return item


def make_formal_cases() -> list[dict]:
    cases = []
    for index, target_mark in enumerate(CONTROL_TARGETS):
        cases.append(
            make_standard_case("control", index, target_mark, blur_radius=0)
        )
    for index, target_mark in enumerate(BLUR_TARGETS):
        radius = 2 if index % 2 == 0 else 3
        cases.append(
            make_standard_case(
                "blur",
                index,
                target_mark,
                blur_radius=radius,
            )
        )
    for index, target_mark in enumerate(SEMANTIC_TARGETS):
        cases.append(make_semantic_case(index, target_mark))
    return cases


def parse_response(response: str) -> tuple[int | None, tuple[float, float] | None]:
    mark_match = MARK_PATTERN.search(response)
    mark = int(mark_match.group(1)) if mark_match else None

    coordinate_match = COORDINATE_PATTERN.search(response)
    if not coordinate_match:
        return mark, None
    x = float(coordinate_match.group(1))
    y = float(coordinate_match.group(2))
    if x > 1 or y > 1:
        if x <= 1000 and y <= 1000:
            x /= 1000
            y /= 1000
        else:
            return mark, None
    if not (0 <= x <= 1 and 0 <= y <= 1):
        return mark, None
    return mark, (x, y)


def candidate_at_coordinate(
    item: dict,
    coordinate: tuple[float, float] | None,
) -> int | None:
    if coordinate is None:
        return None
    image = Image.open(ROOT / item["image"])
    width, height = image.size
    x, y = coordinate
    pixel_x, pixel_y = x * width, y * height

    matches = []
    for candidate in item["candidates"]:
        x1, y1, x2, y2 = candidate["bbox"]
        if x1 <= pixel_x <= x2 and y1 <= pixel_y <= y2:
            area = (x2 - x1) * (y2 - y1)
            matches.append((area, candidate["mark_id"]))
    if not matches:
        return None
    return min(matches)[1]


def evaluate_response(item: dict, response: str) -> dict:
    predicted_mark, coordinate = parse_response(response)
    valid_marks = {candidate["mark_id"] for candidate in item["candidates"]}
    coordinate_mark = candidate_at_coordinate(item, coordinate)

    # This matches the official UI demo: prefer a valid mark, then coordinate.
    if predicted_mark in valid_marks:
        baseline_selection = predicted_mark
    else:
        baseline_selection = coordinate_mark

    # MCCC: when the two model outputs disagree, use the coordinate candidate.
    conflict = (
        predicted_mark in valid_marks
        and coordinate_mark is not None
        and predicted_mark != coordinate_mark
    )
    improved_selection = coordinate_mark if conflict else baseline_selection

    target_mark = item["target_mark"]
    return {
        "predicted_mark": predicted_mark,
        "coordinate_x": coordinate[0] if coordinate else None,
        "coordinate_y": coordinate[1] if coordinate else None,
        "coordinate_mark": coordinate_mark,
        "mark_coordinate_conflict": conflict,
        "baseline_selection": baseline_selection,
        "improved_selection": improved_selection,
        "mark_correct": predicted_mark == target_mark,
        "coordinate_correct": coordinate_mark == target_mark,
        "baseline_success": baseline_selection == target_mark,
        "improved_success": improved_selection == target_mark,
        "corrected_by_mccc": (
            baseline_selection != target_mark
            and improved_selection == target_mark
        ),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)

    summaries = []
    for condition in ("control", "blur", "semantic"):
        condition_rows = grouped[condition]
        count = len(condition_rows)
        summaries.append(
            {
                "condition": condition,
                "n": count,
                "mark_accuracy": sum(r["mark_correct"] for r in condition_rows)
                / count,
                "coordinate_accuracy": sum(
                    r["coordinate_correct"] for r in condition_rows
                )
                / count,
                "baseline_accuracy": sum(
                    r["baseline_success"] for r in condition_rows
                )
                / count,
                "improved_accuracy": sum(
                    r["improved_success"] for r in condition_rows
                )
                / count,
                "conflicts": sum(
                    r["mark_coordinate_conflict"] for r in condition_rows
                ),
                "corrected": sum(
                    r["corrected_by_mccc"] for r in condition_rows
                ),
                "mean_inference_seconds": sum(
                    r["inference_seconds"] for r in condition_rows
                )
                / count,
            }
        )
    return summaries


def main() -> None:
    torch.manual_seed(0)
    FORMAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    FORMAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cases = make_formal_cases()
    (FORMAL_DATA_DIR / "cases.json").write_text(
        json.dumps(cases, indent=2),
        encoding="utf-8",
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print("Loading cached Magma-8B in 4-bit...")
    model, processor = load_model()

    rows = []
    for item in cases:
        response, elapsed = infer(model, processor, item)
        evaluation = evaluate_response(item, response)
        row = {
            "case": item["name"],
            "condition": item["condition"],
            "blur_radius": item["blur_radius"],
            "target_mark": item["target_mark"],
            "response": response,
            "inference_seconds": round(elapsed, 3),
            **evaluation,
        }
        rows.append(row)
        print(
            f"{item['name']}: target={item['target_mark']} "
            f"baseline={evaluation['baseline_selection']} "
            f"mccc={evaluation['improved_selection']} "
            f"base_ok={evaluation['baseline_success']} "
            f"mccc_ok={evaluation['improved_success']} "
            f"response={response!r}"
        )

    summaries = summarize(rows)
    for summary in summaries:
        print(
            "SUMMARY "
            f"{summary['condition']}: n={summary['n']} "
            f"mark={summary['mark_accuracy']:.3f} "
            f"coord={summary['coordinate_accuracy']:.3f} "
            f"baseline={summary['baseline_accuracy']:.3f} "
            f"mccc={summary['improved_accuracy']:.3f} "
            f"corrected={summary['corrected']}"
        )

    (FORMAL_RESULTS_DIR / "results.json").write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8",
    )
    (FORMAL_RESULTS_DIR / "summary.json").write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8",
    )
    write_csv(FORMAL_RESULTS_DIR / "results.csv", rows)
    write_csv(FORMAL_RESULTS_DIR / "summary.csv", summaries)
    print(f"Saved formal results: {FORMAL_RESULTS_DIR}")
    print(
        "Peak GPU memory GiB:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    )


if __name__ == "__main__":
    main()
