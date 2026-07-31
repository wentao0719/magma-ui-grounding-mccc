"""Create report-ready figures from the formal Magma experiment results."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "formal"
DATA_DIR = ROOT / "data" / "formal"
PAIRED_RESULTS_DIR = ROOT / "results" / "paired_blur"
FIGURES_DIR = ROOT / "figures"

COLORS = {
    "ink": "#18212B",
    "muted": "#637083",
    "grid": "#D9DEE7",
    "baseline": "#4C78A8",
    "mccc": "#59A14F",
    "mark": "#E15759",
    "coordinate": "#F28E2B",
    "target": "#2CA02C",
    "selected": "#D62728",
    "point": "#1F77B4",
    "panel": "#F7F9FC",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        (
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
            if bold
            else "/System/Library/Fonts/Supplemental/Arial.ttf"
        ),
        (
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/dejavu/DejaVuSans.ttf"
        ),
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_centered(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    text_font,
    fill: str,
) -> None:
    box = draw.textbbox((0, 0), text, font=text_font)
    width = box[2] - box[0]
    height = box[3] - box[1]
    draw.text(
        (xy[0] - width / 2, xy[1] - height / 2 - box[1]),
        text,
        font=text_font,
        fill=fill,
    )


def draw_bar_chart(
    image: Image.Image,
    box: tuple[int, int, int, int],
    title: str,
    categories: list[str],
    series: list[tuple[str, list[float], str]],
) -> None:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=18, fill="white", outline=COLORS["grid"], width=2)
    draw.text((left + 28, top + 22), title, font=font(28, bold=True), fill=COLORS["ink"])

    plot_left = left + 86
    plot_right = right - 32
    plot_top = top + 90
    plot_bottom = bottom - 92
    plot_width = plot_right - plot_left
    plot_height = plot_bottom - plot_top

    for value in range(0, 101, 25):
        y = plot_bottom - plot_height * value / 100
        draw.line(
            (plot_left, y, plot_right, y),
            fill=COLORS["grid"],
            width=2 if value == 0 else 1,
        )
        draw.text(
            (plot_left - 58, y - 11),
            f"{value}%",
            font=font(18),
            fill=COLORS["muted"],
        )

    group_width = plot_width / len(categories)
    bar_width = min(58, group_width / (len(series) + 1))
    gap = 12
    total_width = len(series) * bar_width + (len(series) - 1) * gap

    for category_index, category in enumerate(categories):
        center = plot_left + group_width * (category_index + 0.5)
        for series_index, (_, values, color) in enumerate(series):
            value = values[category_index] * 100
            x1 = center - total_width / 2 + series_index * (bar_width + gap)
            x2 = x1 + bar_width
            y1 = plot_bottom - plot_height * value / 100
            draw.rounded_rectangle(
                (x1, y1, x2, plot_bottom),
                radius=7,
                fill=color,
            )
            draw_centered(
                draw,
                ((x1 + x2) / 2, y1 - 18),
                f"{value:.1f}",
                font(17, bold=True),
                COLORS["ink"],
            )
        draw_centered(
            draw,
            (center, plot_bottom + 34),
            category,
            font(19),
            COLORS["ink"],
        )

    legend_x = left + 28
    legend_y = bottom - 42
    for name, _, color in series:
        draw.rounded_rectangle(
            (legend_x, legend_y, legend_x + 24, legend_y + 18),
            radius=4,
            fill=color,
        )
        draw.text(
            (legend_x + 34, legend_y - 2),
            name,
            font=font(17),
            fill=COLORS["ink"],
        )
        legend_x += 34 + draw.textlength(name, font=font(17)) + 38


def make_performance_figure(summary: list[dict]) -> None:
    lookup = {item["condition"]: item for item in summary}
    categories = ["Control", "Blur", "Semantic"]
    conditions = ["control", "blur", "semantic"]
    baseline = [lookup[name]["baseline_accuracy"] for name in conditions]
    improved = [lookup[name]["improved_accuracy"] for name in conditions]
    mark = [lookup[name]["mark_accuracy"] for name in conditions]
    coordinate = [lookup[name]["coordinate_accuracy"] for name in conditions]

    total_n = sum(lookup[name]["n"] for name in conditions)
    overall_baseline = (
        sum(lookup[name]["baseline_accuracy"] * lookup[name]["n"] for name in conditions)
        / total_n
    )
    overall_improved = (
        sum(lookup[name]["improved_accuracy"] * lookup[name]["n"] for name in conditions)
        / total_n
    )

    image = Image.new("RGB", (1900, 980), COLORS["panel"])
    draw = ImageDraw.Draw(image)
    draw.text(
        (60, 34),
        "Magma UI Grounding: Failure Analysis and MCCC",
        font=font(38, bold=True),
        fill=COLORS["ink"],
    )
    draw.text(
        (60, 84),
        "24 deterministic synthetic UI cases; accuracy is the fraction of successful clicks.",
        font=font(21),
        fill=COLORS["muted"],
    )

    draw_bar_chart(
        image,
        (45, 135, 940, 930),
        "Action success before and after correction",
        [*categories, "Overall"],
        [
            ("Official priority rule", [*baseline, overall_baseline], COLORS["baseline"]),
            ("MCCC", [*improved, overall_improved], COLORS["mccc"]),
        ],
    )
    draw_bar_chart(
        image,
        (965, 135, 1855, 930),
        "Raw output accuracy by component",
        categories,
        [
            ("Mark accuracy", mark, COLORS["mark"]),
            ("Coordinate accuracy", coordinate, COLORS["coordinate"]),
        ],
    )
    image.save(FIGURES_DIR / "performance_summary.png")


def make_paired_blur_figure(summary: dict) -> None:
    clean = summary["clean"]
    paired_blur = summary["paired_blur"]

    image = Image.new("RGB", (1900, 820), COLORS["panel"])
    draw = ImageDraw.Draw(image)
    draw.text(
        (60, 34),
        "Paired Blur Supplement: Same Layout, Target, and Mark IDs",
        font=font(38, bold=True),
        fill=COLORS["ink"],
    )
    draw.text(
        (60, 84),
        "Eight clean controls and their Gaussian-blurred counterparts; only blur changes within each pair.",
        font=font(21),
        fill=COLORS["muted"],
    )

    draw_bar_chart(
        image,
        (45, 135, 940, 770),
        "Raw grounding outputs",
        ["Clean", "Paired blur"],
        [
            (
                "Mark accuracy",
                [clean["mark_accuracy"], paired_blur["mark_accuracy"]],
                COLORS["mark"],
            ),
            (
                "Coordinate accuracy",
                [clean["coordinate_accuracy"], paired_blur["coordinate_accuracy"]],
                COLORS["coordinate"],
            ),
        ],
    )
    draw_bar_chart(
        image,
        (965, 135, 1855, 770),
        "Action success",
        ["Clean", "Paired blur"],
        [
            (
                "Official priority rule",
                [clean["baseline_accuracy"], paired_blur["baseline_accuracy"]],
                COLORS["baseline"],
            ),
            (
                "MCCC",
                [clean["mccc_accuracy"], paired_blur["mccc_accuracy"]],
                COLORS["mccc"],
            ),
        ],
    )
    image.save(FIGURES_DIR / "paired_blur_summary.png")


def load_cases() -> dict[str, dict]:
    cases = json.loads((DATA_DIR / "cases.json").read_text(encoding="utf-8"))
    return {item["name"]: item for item in cases}


def load_results() -> dict[str, dict]:
    results = json.loads((RESULTS_DIR / "results.json").read_text(encoding="utf-8"))
    return {item["case"]: item for item in results}


def candidate_bbox(item: dict, mark_id: int | None) -> list[int] | None:
    if mark_id is None:
        return None
    for candidate in item["candidates"]:
        if candidate["mark_id"] == mark_id:
            return candidate["bbox"]
    return None


def annotated_case(case: dict, result: dict) -> Image.Image:
    image = Image.open(ROOT / case["image"]).convert("RGB")
    draw = ImageDraw.Draw(image)
    target_bbox = candidate_bbox(case, case["target_mark"])
    selected_bbox = candidate_bbox(case, result["baseline_selection"])

    if target_bbox:
        draw.rectangle(target_bbox, outline=COLORS["target"], width=7)
    if selected_bbox and selected_bbox != target_bbox:
        draw.rectangle(selected_bbox, outline=COLORS["selected"], width=7)
    if result["coordinate_x"] is not None and result["coordinate_y"] is not None:
        x = round(result["coordinate_x"] * image.width)
        y = round(result["coordinate_y"] * image.height)
        draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill=COLORS["point"], outline="white", width=3)
    return image


def wrapped_lines(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False)


def make_qualitative_figure(cases: dict[str, dict], results: dict[str, dict]) -> None:
    examples = [
        (
            "blur_05",
            "Moderate blur: mark-coordinate conflict",
            "Target Mark 10. Model: Mark 4, but coordinate falls inside Mark 10. "
            "Official rule fails; MCCC changes the selection to Mark 10.",
        ),
        (
            "semantic_05",
            "Semantic distractor: consistent but wrong",
            "Target Mark 17 is 'Submit'. Both mark and coordinate select Mark 1 "
            "('Submit Form'). No conflict is present, so MCCC correctly abstains.",
        ),
    ]
    canvas = Image.new("RGB", (2100, 1160), COLORS["panel"])
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (60, 34),
        "Representative Failure Cases",
        font=font(40, bold=True),
        fill=COLORS["ink"],
    )
    draw.text(
        (60, 88),
        "Green: target element   Red: official selected element   Blue dot: predicted coordinate",
        font=font(22),
        fill=COLORS["muted"],
    )

    panel_width = 970
    for index, (case_name, heading, description) in enumerate(examples):
        x0 = 55 + index * 1015
        y0 = 145
        draw.rounded_rectangle(
            (x0, y0, x0 + panel_width, 1100),
            radius=18,
            fill="white",
            outline=COLORS["grid"],
            width=2,
        )
        draw.text(
            (x0 + 28, y0 + 24),
            heading,
            font=font(27, bold=True),
            fill=COLORS["ink"],
        )
        example_image = annotated_case(cases[case_name], results[case_name])
        example_image.thumbnail((910, 682), Image.Resampling.LANCZOS)
        image_x = x0 + (panel_width - example_image.width) // 2
        image_y = y0 + 85
        canvas.paste(example_image, (image_x, image_y))

        text_y = image_y + example_image.height + 22
        result = results[case_name]
        response = f"Raw response: {result['response']}"
        for line in wrapped_lines(response, 82):
            draw.text(
                (x0 + 28, text_y),
                line,
                font=font(20),
                fill=COLORS["ink"],
            )
            text_y += 27
        for line in wrapped_lines(description, 82):
            draw.text(
                (x0 + 28, text_y + 6),
                line,
                font=font(20),
                fill=COLORS["muted"],
            )
            text_y += 27

    canvas.save(FIGURES_DIR / "qualitative_examples.png")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    paired_summary = json.loads(
        (PAIRED_RESULTS_DIR / "summary.json").read_text(encoding="utf-8")
    )
    cases = load_cases()
    results = load_results()
    make_performance_figure(summary)
    make_paired_blur_figure(paired_summary)
    make_qualitative_figure(cases, results)
    print(FIGURES_DIR / "performance_summary.png")
    print(FIGURES_DIR / "paired_blur_summary.png")
    print(FIGURES_DIR / "qualitative_examples.png")


if __name__ == "__main__":
    main()
