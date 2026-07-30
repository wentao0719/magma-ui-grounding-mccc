"""Run a three-case Magma UI-grounding pilot on Genkai.

The script creates synthetic, copyright-free UI screenshots, runs the official
Magma-style grounding prompt, and stores the raw responses for inspection.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig


MODEL_ID = "microsoft/Magma-8B"
MODEL_REVISION = "4159b1dedade8f88b5bbaaae7810299dee5228f5"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "pilot"
RESULTS_DIR = ROOT / "results"
INSTRUCTION = "press the button labeled exactly 'Submit'"

CASES = [
    {
        "name": "normal",
        "labels": ["Search", "Settings", "Upload", "Cancel", "Submit", "Help"],
        "target_mark": 4,
        "columns": 2,
        "button_size": (280, 80),
        "gap": (60, 48),
        "font_size": 26,
    },
    {
        "name": "small_target",
        "labels": [
            "Search",
            "Settings",
            "Upload",
            "Cancel",
            "Help",
            "Continue",
            "Back",
            "Save",
            "Submit",
            "Preview",
            "Share",
            "Finish",
        ],
        "target_mark": 8,
        "columns": 3,
        "button_size": (150, 34),
        "gap": (75, 32),
        "font_size": 14,
    },
    {
        "name": "crowded_similar",
        "labels": [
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
            "Submit",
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
        ],
        "target_mark": 17,
        "columns": 5,
        "button_size": (150, 48),
        "gap": (24, 30),
        "font_size": 15,
    },
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = [
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: str,
) -> None:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    width = right - left
    height = bottom - top
    x = box[0] + (box[2] - box[0] - width) / 2
    y = box[1] + (box[3] - box[1] - height) / 2 - top
    draw.text((x, y), text, font=font, fill=fill)


def make_case(config: dict) -> dict:
    width, height = 1024, 768
    image = Image.new("RGB", (width, height), "#F5F7FA")
    draw = ImageDraw.Draw(image)
    title_font = load_font(30, bold=True)
    label_font = load_font(config["font_size"])
    mark_font = load_font(13, bold=True)

    draw.text((40, 32), "Synthetic Form", font=title_font, fill="#20242A")
    draw.text(
        (40, 78),
        "Choose the requested action.",
        font=load_font(18),
        fill="#59636E",
    )

    columns = config["columns"]
    rows = (len(config["labels"]) + columns - 1) // columns
    button_width, button_height = config["button_size"]
    gap_x, gap_y = config["gap"]
    grid_width = columns * button_width + (columns - 1) * gap_x
    grid_height = rows * button_height + (rows - 1) * gap_y
    start_x = (width - grid_width) // 2
    start_y = 135 + max(0, (height - 170 - grid_height) // 2)

    candidates = []
    for mark_id, label in enumerate(config["labels"]):
        row, column = divmod(mark_id, columns)
        x1 = start_x + column * (button_width + gap_x)
        y1 = start_y + row * (button_height + gap_y)
        x2 = x1 + button_width
        y2 = y1 + button_height
        bbox = (x1, y1, x2, y2)

        draw.rounded_rectangle(
            bbox,
            radius=max(4, min(12, button_height // 5)),
            fill="#E6EBF1",
            outline="#687482",
            width=2,
        )
        draw_centered_text(draw, bbox, label, label_font, "#18202A")

        mark_box = (x1 - 10, y1 - 13, x1 + 25, y1 + 15)
        draw.rounded_rectangle(mark_box, radius=5, fill="#D62828")
        draw_centered_text(draw, mark_box, str(mark_id), mark_font, "white")
        candidates.append({"mark_id": mark_id, "label": label, "bbox": list(bbox)})

    image_path = DATA_DIR / f"{config['name']}.png"
    image.save(image_path)
    return {
        "name": config["name"],
        "image": str(image_path.relative_to(ROOT)),
        "instruction": INSTRUCTION,
        "target_mark": config["target_mark"],
        "target_bbox": candidates[config["target_mark"]]["bbox"],
        "candidates": candidates,
    }


def load_model():
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=True,
        device_map={"": 0},
        quantization_config=quantization_config,
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=True,
        use_fast=False,
    )
    model.eval()
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
    return model, processor


def infer(model, processor, item: dict) -> tuple[str, float]:
    image = Image.open(ROOT / item["image"]).convert("RGB")
    user_prompt = (
        "<image_start><image><image_end>\n"
        f'In this view I need to click a button to "{item["instruction"]}". '
        "Provide the coordinates and the mark index of the containing bounding "
        "box if applicable."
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

    cases = [make_case(config) for config in CASES]
    (DATA_DIR / "cases.json").write_text(
        json.dumps(cases, indent=2),
        encoding="utf-8",
    )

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

    output_path = RESULTS_DIR / "ui_pilot_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results: {output_path}")
    print(
        "Peak GPU memory GiB:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    )


if __name__ == "__main__":
    main()
