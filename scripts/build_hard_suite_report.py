"""Build a compact visual report from the final Qwen3-0.6B and Qwen3-8B hard-suite runs. Accuracy uses the manually reviewed final answers, while timing and token costs come directly from the recorded CSV artifacts."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments" / "qwen3-hard-suite-comparison"
CONDITIONS = (
    "direct",
    "text_reasoning",
    "latent_0_steps_3_experts",
    "latent_1_steps_3_experts",
    "latent_5_steps_3_experts",
    "latent_10_steps_3_experts",
)
LABELS = ("Direct", "TextMAS", "Latent-0", "Latent-1", "Latent-5", "Latent-10")
ACCURACY = {
    "Qwen3-0.6B": (0, 10, 20, 10, 20, 30),
    "Qwen3-8B": (70, 90, 90, 90, 90, 90),
}
COLORS = {"Qwen3-0.6B": "#F59E0B", "Qwen3-8B": "#2563EB"}


def font(size: int, bold: bool = False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    path = Path("C:/Windows/Fonts") / name
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def canvas(title: str, subtitle: str):
    image = Image.new("RGB", (1800, 1080), "#F8FAFC")
    draw = ImageDraw.Draw(image)
    draw.text((90, 55), title, fill="#0F172A", font=font(48, True))
    draw.text((90, 120), subtitle, fill="#475569", font=font(25))
    return image, draw


def axes(draw, left=150, top=220, right=1720, bottom=900, maximum=100, suffix="%"):
    draw.line((left, top, left, bottom), fill="#64748B", width=3)
    draw.line((left, bottom, right, bottom), fill="#64748B", width=3)
    for value in range(0, maximum + 1, maximum // 5):
        y = bottom - (bottom - top) * value / maximum
        draw.line((left, y, right, y), fill="#CBD5E1", width=2)
        label = f"{value}{suffix}"
        draw.text((left - 95, y - 15), label, fill="#475569", font=font(21))
    return left, top, right, bottom


def legend(draw, x=1280, y=155):
    for index, model in enumerate(ACCURACY):
        offset = index * 220
        draw.rounded_rectangle((x + offset, y, x + offset + 32, y + 32), 6, fill=COLORS[model])
        draw.text((x + offset + 44, y + 2), model, fill="#1E293B", font=font(22, True))


def accuracy_chart():
    image, draw = canvas(
        "Qwen3 model boyutuna göre doğruluk",
        "Hard-suite-001 · 10 soru · Ham cevapların manuel değerlendirmesi",
    )
    left, top, right, bottom = axes(draw)
    legend(draw, 1170, 160)
    group_width = (right - left) / len(LABELS)
    bar_width = 72
    for index, label in enumerate(LABELS):
        center = left + group_width * (index + 0.5)
        for model_index, model in enumerate(ACCURACY):
            value = ACCURACY[model][index]
            x0 = center + (model_index - 1) * bar_width + 8
            x1 = x0 + bar_width - 12
            y0 = bottom - (bottom - top) * value / 100
            draw.rounded_rectangle((x0, y0, x1, bottom), 8, fill=COLORS[model])
            draw.text((x0 + 7, y0 - 34), f"{value}%", fill="#0F172A", font=font(21, True))
        box = draw.textbbox((0, 0), label, font=font(21))
        draw.text((center - (box[2] - box[0]) / 2, bottom + 28), label, fill="#334155", font=font(21))
    image.save(OUTPUT / "accuracy_by_method.png")


def latent_chart():
    image, draw = canvas(
        "Latent adım sayısı ve doğruluk",
        "Latent-0 aynı multi-agent/KV akışını latent enjeksiyon olmadan kontrol eder",
    )
    left, top, right, bottom = axes(draw)
    legend(draw, 1170, 160)
    steps = (0, 1, 5, 10)
    indices = (2, 3, 4, 5)
    for model in ACCURACY:
        points = []
        for position, index in enumerate(indices):
            x = left + (right - left) * position / (len(indices) - 1)
            value = ACCURACY[model][index]
            y = bottom - (bottom - top) * value / 100
            points.append((x, y))
        draw.line(points, fill=COLORS[model], width=8)
        for (x, y), index in zip(points, indices):
            draw.ellipse((x - 14, y - 14, x + 14, y + 14), fill=COLORS[model], outline="white", width=4)
            draw.text((x - 22, y - 52), f"{ACCURACY[model][index]}%", fill="#0F172A", font=font(23, True))
    for position, step in enumerate(steps):
        x = left + (right - left) * position / (len(steps) - 1)
        draw.text((x - 12, bottom + 28), str(step), fill="#334155", font=font(24, True))
    draw.text((790, 980), "Latent step", fill="#334155", font=font(25, True))
    image.save(OUTPUT / "accuracy_by_latent_step.png")


def load_costs():
    costs = {}
    for model, folder in (("Qwen3-0.6B", "qwen3-0.6b"), ("Qwen3-8B", "qwen3-8b")):
        path = ROOT / "experiments" / folder / "hard-suite-001" / "accuracy_summary.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = {row["condition"]: row for row in csv.DictReader(handle)}
        costs[model] = {
            condition: {
                "seconds": float(rows[condition]["elapsed_seconds"]) / 10,
                "tokens": float(rows[condition]["generated_tokens"]) / 10,
            }
            for condition in CONDITIONS
        }
    return costs


def cost_chart():
    costs = load_costs()
    image, draw = canvas(
        "Soru başına ölçülen üretim maliyeti",
        "Sol: duvar saati · Sağ: görünür üretilen token · prompt ve latent tokenlar ayrı kaydedilmiştir",
    )
    panels = ((120, 250, 860, 880, "seconds", "Süre (sn)", 25), (970, 250, 1710, 880, "tokens", "Token", 1000))
    for left, top, right, bottom, metric, title, maximum in panels:
        draw.text((left, 190), title, fill="#0F172A", font=font(29, True))
        draw.line((left, top, left, bottom), fill="#64748B", width=3)
        draw.line((left, bottom, right, bottom), fill="#64748B", width=3)
        for tick in range(0, 6):
            value = maximum * tick / 5
            y = bottom - (bottom - top) * tick / 5
            draw.line((left, y, right, y), fill="#CBD5E1", width=2)
            draw.text((left - 70, y - 13), f"{value:.0f}", fill="#475569", font=font(18))
        group = (right - left) / len(LABELS)
        for index, label in enumerate(LABELS):
            center = left + group * (index + 0.5)
            for model_index, model in enumerate(ACCURACY):
                value = costs[model][CONDITIONS[index]][metric]
                x0 = center + (model_index - 1) * 34 + 5
                x1 = x0 + 29
                y0 = bottom - (bottom - top) * min(value, maximum) / maximum
                draw.rectangle((x0, y0, x1, bottom), fill=COLORS[model])
            short = label.replace("Latent-", "L")
            draw.text((center - 26, bottom + 20), short, fill="#334155", font=font(16))
    legend(draw, 1170, 160)
    image.save(OUTPUT / "time_and_token_cost.png")


def write_data():
    costs = load_costs()
    with (OUTPUT / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ("model", "condition", "manual_correct", "total", "accuracy", "seconds_per_question", "generated_tokens_per_question")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for model in ACCURACY:
            for index, condition in enumerate(CONDITIONS):
                writer.writerow(
                    {
                        "model": model,
                        "condition": condition,
                        "manual_correct": ACCURACY[model][index] // 10,
                        "total": 10,
                        "accuracy": ACCURACY[model][index] / 100,
                        "seconds_per_question": round(costs[model][condition]["seconds"], 3),
                        "generated_tokens_per_question": round(costs[model][condition]["tokens"], 1),
                    }
                )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print("[1/4] Writing comparison table")
    write_data()
    print("[2/4] Rendering method accuracy")
    accuracy_chart()
    print("[3/4] Rendering latent-step accuracy")
    latent_chart()
    print("[4/4] Rendering time and token cost")
    cost_chart()
    print(f"Report artifacts saved to {OUTPUT}")


if __name__ == "__main__":
    main()
