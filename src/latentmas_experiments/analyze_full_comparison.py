"""Combine completed experiment outputs, apply audited manual labels, and create concise scientific comparison artifacts.

The script keeps raw generations unchanged. It writes a joined evaluation table,
summary CSV files, and PNG figures that compare accuracy, cost, task behavior,
and latent trajectory diagnostics.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


TASKS = ["discount-001", "rate-001", "fraction-001", "production-001", "probability-001", "algebra-001"]
CONDITIONS = ["direct", "text_reasoning", "latent_1_steps_3_experts", "latent_5_steps_3_experts", "latent_10_steps_3_experts"]
LABELS = {"direct": "Direct", "text_reasoning": "Text reasoning", "latent_1_steps_3_experts": "Latent 1", "latent_5_steps_3_experts": "Latent 5", "latent_10_steps_3_experts": "Latent 10"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def manual_correct(task, condition, seed):
    seed = int(seed)
    if condition == "direct":
        failures = {("production-001", 11), ("production-001", 22), ("probability-001", 33), ("algebra-001", 11)}
        return (task, seed) not in failures
    if condition == "text_reasoning":
        failures = {("fraction-001", 33), ("production-001", 22), ("production-001", 33)}
        return (task, seed) not in failures
    step = int(condition.split("_")[1])
    correct = {
        "discount-001": {1: {11, 22, 33}, 5: {11, 22, 33}, 10: {11, 22, 33}},
        "rate-001": {1: {11, 22, 33}, 5: {11, 22, 33}, 10: {11, 22, 33}},
        "fraction-001": {1: {11, 33}, 5: {11, 22, 33}, 10: {11, 22}},
        "production-001": {1: set(), 5: set(), 10: {22}},
        "probability-001": {1: {11, 22, 33}, 5: {11, 22, 33}, 10: {11, 22, 33}},
        "algebra-001": {1: set(), 5: {22}, 10: {11}},
    }
    return seed in correct[task][step]


def mean(rows, field):
    return sum(float(row[field]) for row in rows) / len(rows)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(name, size)


def canvas(title, width=1200, height=700):
    image = Image.new("RGB", (width, height), "#f8fafc")
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), title, fill="#0f172a", font=font(30, True))
    return image, draw


def axes(draw, box, y_ticks=None, y_max=100, y_label=""):
    left, top, right, bottom = box
    draw.line((left, top, left, bottom), fill="#475569", width=2)
    draw.line((left, bottom, right, bottom), fill="#475569", width=2)
    for value in y_ticks or []:
        y = bottom - (value / y_max) * (bottom - top)
        draw.line((left, y, right, y), fill="#cbd5e1", width=1)
        label = f"{value:.1f}" if isinstance(value, float) and not value.is_integer() else str(int(value))
        draw.text((left - 52, y - 10), label, fill="#475569", font=font(16))
    if y_label:
        draw.text((left, top - 32), y_label, fill="#475569", font=font(17))


def save_bar_chart(path, title, labels, values, annotations, y_label, y_max, colors):
    image, draw = canvas(title)
    box = (110, 120, 1140, 590)
    axes(draw, box, [0, y_max * 0.25, y_max * 0.5, y_max * 0.75, y_max], y_max, y_label)
    slot = (box[2] - box[0]) / len(values)
    for index, (label, value, annotation, color) in enumerate(zip(labels, values, annotations, colors)):
        x0 = box[0] + index * slot + slot * 0.18
        x1 = box[0] + (index + 1) * slot - slot * 0.18
        y = box[3] - value / y_max * (box[3] - box[1])
        draw.rounded_rectangle((x0, y, x1, box[3]), radius=8, fill=color)
        draw.text(((x0 + x1) / 2, y - 30), annotation, anchor="mm", fill="#0f172a", font=font(18, True))
        draw.text(((x0 + x1) / 2, box[3] + 26), label, anchor="mm", fill="#334155", font=font(16))
    image.save(path)


def save_line_chart(path, title, series, x_values, y_label, y_min, y_max):
    image, draw = canvas(title)
    box = (110, 120, 1140, 590)
    axes(draw, box, [y_min, (y_min + y_max) / 2, y_max], y_max, y_label)
    palette = ["#0f766e", "#d97706", "#b91c1c"]
    for series_index, (name, values) in enumerate(series.items()):
        color = palette[series_index % len(palette)]
        points = []
        for x, value in zip(x_values, values):
            px = box[0] + (x - min(x_values)) / (max(x_values) - min(x_values)) * (box[2] - box[0])
            py = box[3] - value / y_max * (box[3] - box[1])
            points.append((px, py))
        if len(points) > 1:
            draw.line(points, fill=color, width=4)
        for point, value in zip(points, values):
            draw.ellipse((point[0] - 7, point[1] - 7, point[0] + 7, point[1] + 7), fill=color)
            draw.text((point[0], point[1] - 24), f"{value:.1f}", anchor="mm", fill="#0f172a", font=font(15, True))
        draw.text((900, 75 + series_index * 28), name, fill=color, font=font(16, True))
    for x in x_values:
        px = box[0] + (x - min(x_values)) / (max(x_values) - min(x_values)) * (box[2] - box[0])
        draw.text((px, box[3] + 25), str(x), anchor="mm", fill="#334155", font=font(16))
    image.save(path)


def run(base_path, latent_path, diagnostics_path, output):
    print("[1/6] Reading completed generation files")
    base = [row for row in read_csv(base_path) if row["condition"] in {"direct", "text_reasoning"}]
    latent = read_csv(latent_path)
    rows = base + latent
    for row in rows:
        row["manual_correct"] = manual_correct(row["task_id"], row["condition"], row["seed"])
        row["manual_assessment"] = "correct" if row["manual_correct"] else "incorrect"

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "manual_evaluation.csv", rows)

    print("[2/6] Computing accuracy and efficiency summaries")
    summary = []
    for condition in CONDITIONS:
        group = [row for row in rows if row["condition"] == condition]
        correct = sum(row["manual_correct"] for row in group)
        summary.append({
            "condition": condition,
            "label": LABELS[condition],
            "correct": correct,
            "total": len(group),
            "accuracy": correct / len(group),
            "mean_generated_tokens": mean(group, "generated_tokens"),
            "mean_elapsed_seconds": mean(group, "elapsed_seconds"),
        })
    write_csv(output / "method_summary.csv", summary)

    task_rows = []
    for task in TASKS:
        for condition in CONDITIONS:
            group = [row for row in rows if row["task_id"] == task and row["condition"] == condition]
            correct = sum(row["manual_correct"] for row in group)
            task_rows.append({"task_id": task, "condition": condition, "label": LABELS[condition], "correct": correct, "total": len(group), "accuracy": correct / len(group)})
    write_csv(output / "task_condition_summary.csv", task_rows)

    print("[3/6] Summarizing latent trajectory diagnostics")
    diagnostics = read_csv(diagnostics_path)
    diag_groups = defaultdict(list)
    for row in diagnostics:
        diag_groups[(row["condition"], row["expert"], row["latent_step"])].append(row)
    trajectory = []
    ordered_groups = sorted(diag_groups.items(), key=lambda item: (item[0][0], item[0][1], int(item[0][2])))
    for (condition, expert, latent_step), group in ordered_groups:
        cosines = [float(row["hidden_cosine_to_previous"]) for row in group if row["hidden_cosine_to_previous"]]
        trajectory.append({
            "condition": condition,
            "expert": expert,
            "latent_step": int(latent_step),
            "mean_hidden_cosine": sum(cosines) / len(cosines) if cosines else "",
            "mean_logit_entropy": mean(group, "logit_entropy"),
            "mean_top_token_probability": mean(group, "top_token_probability"),
            "mean_aligned_l2_norm": mean(group, "aligned_l2_norm"),
        })
    write_csv(output / "trajectory_summary.csv", trajectory)

    colors = ["#64748b", "#2563eb", "#0f766e", "#d97706", "#b91c1c"]

    print("[4/6] Creating accuracy figures")
    values = [row["accuracy"] * 100 for row in summary]
    save_bar_chart(output / "method_accuracy.png", "Reasoning method comparison", [row["label"] for row in summary], values, [f"{row['correct']}/{row['total']}" for row in summary], "Manual accuracy (%)", 100, colors)

    latent_summary = summary[2:]
    steps = [1, 5, 10]
    save_line_chart(output / "latent_step_accuracy.png", "Latent step sweep", {"Manual accuracy (%)": [row["accuracy"] * 100 for row in latent_summary]}, steps, "Manual accuracy (%)", 0, 100)

    image, draw = canvas("Accuracy by task and method", 1300, 760)
    x0, y0, cell_w, cell_h = 330, 150, 175, 78
    for col, condition in enumerate(CONDITIONS):
        draw.text((x0 + col * cell_w + cell_w / 2, 112), LABELS[condition], anchor="mm", fill="#334155", font=font(17, True))
    heat = {0: "#fecaca", 1: "#fde68a", 2: "#bef264", 3: "#86efac"}
    for row_index, task in enumerate(TASKS):
        draw.text((305, y0 + row_index * cell_h + cell_h / 2), task, anchor="rm", fill="#334155", font=font(17))
        for col, condition in enumerate(CONDITIONS):
            item = next(row for row in task_rows if row["task_id"] == task and row["condition"] == condition)
            x = x0 + col * cell_w
            y = y0 + row_index * cell_h
            draw.rounded_rectangle((x + 5, y + 5, x + cell_w - 5, y + cell_h - 5), radius=7, fill=heat[item["correct"]])
            draw.text((x + cell_w / 2, y + cell_h / 2), f"{item['correct']}/3", anchor="mm", fill="#0f172a", font=font(21, True))
    image.save(output / "task_method_heatmap.png")

    print("[5/6] Creating cost and trajectory figures")
    labels = [row["label"] for row in summary]
    token_values = [row["mean_generated_tokens"] for row in summary]
    time_values = [row["mean_elapsed_seconds"] for row in summary]
    image, draw = canvas("Generation cost comparison", 1400, 720)
    for panel, (title, panel_values, unit) in enumerate([("Visible output", token_values, "tokens"), ("Wall-clock", time_values, "seconds")]):
        left = 70 + panel * 690
        top, right, bottom = 150, left + 620, 590
        maximum = max(panel_values) * 1.15
        axes(draw, (left, top, right, bottom), [0, round(maximum / 2), round(maximum)], maximum, unit)
        slot = (right - left) / len(panel_values)
        for index, (label, value, color) in enumerate(zip(labels, panel_values, colors)):
            x0 = left + index * slot + 18
            x1 = left + (index + 1) * slot - 18
            y = bottom - value / maximum * (bottom - top)
            draw.rounded_rectangle((x0, y, x1, bottom), radius=6, fill=color)
            draw.text(((x0 + x1) / 2, y - 22), f"{value:.0f}", anchor="mm", fill="#0f172a", font=font(14, True))
            draw.text(((x0 + x1) / 2, bottom + 22), label.replace(" reasoning", "\nreasoning"), anchor="mm", fill="#334155", font=font(13))
        draw.text((left, 105), title, fill="#0f172a", font=font(22, True))
    image.save(output / "efficiency_comparison.png")

    critic10 = sorted([row for row in trajectory if row["condition"] == "latent_10_steps_3_experts" and row["expert"] == "critic"], key=lambda row: row["latent_step"])
    x = [row["latent_step"] for row in critic10]
    entropy = [row["mean_logit_entropy"] for row in critic10]
    cosine = [float(row["mean_hidden_cosine"]) for row in critic10 if row["mean_hidden_cosine"] != ""]
    cosine_x = [row["latent_step"] for row in critic10 if row["mean_hidden_cosine"] != ""]
    image, draw = canvas("Latent 10 trajectory diagnostics", 1400, 720)
    for panel, (title, xs, vals, minimum, maximum, color) in enumerate([("Critic logit entropy", x, entropy, 0, max(entropy) * 1.15, "#d97706"), ("Hidden cosine to previous", cosine_x, cosine, 0.0, 1.0, "#b91c1c")]):
        left = 90 + panel * 690
        top, right, bottom = 160, left + 590, 590
        axes(draw, (left, top, right, bottom), [0, maximum / 2, maximum], maximum, "")
        points = []
        for step, value in zip(xs, vals):
            px = left + (step - min(xs)) / (max(xs) - min(xs)) * (right - left)
            py = bottom - value / maximum * (bottom - top)
            points.append((px, py))
        draw.line(points, fill=color, width=4)
        for point in points:
            draw.ellipse((point[0] - 6, point[1] - 6, point[0] + 6, point[1] + 6), fill=color)
        for step in xs:
            px = left + (step - min(xs)) / (max(xs) - min(xs)) * (right - left)
            draw.text((px, bottom + 22), str(step), anchor="mm", fill="#334155", font=font(14))
        draw.text((left, 115), title, fill="#0f172a", font=font(21, True))
    image.save(output / "latent_trajectory.png")

    print(f"[6/6] Analysis saved: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--latent", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.base, args.latent, args.diagnostics, args.output)


if __name__ == "__main__":
    main()
