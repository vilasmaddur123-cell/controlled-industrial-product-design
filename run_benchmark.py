"""
Benchmark & Evaluation Suite:
Executes evaluation across conditions A (Naive), B (LLM-Engineered), and C (ControlNet Guided)
across component specifications and seeds, computing SSIM, CLIPScore, VLM accuracy, and Human Rating.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.spec_parser import SpecParser
from src.prompt_synthesizer import PromptSynthesizer
from src.outline_renderer import OutlineRenderer
from src.generator import ImageGenerator
from src.evaluator import SpecEvaluator

def run_benchmark(dataset_path: str = "dataset/industrial_specs.json",
                  num_specs: int = 40,
                  seeds: list = [42, 101],
                  output_dir: str = "outputs/benchmark"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)

    with open(dataset_path, "r", encoding="utf-8") as f:
        all_specs = json.load(f)

    specs = all_specs[:num_specs]
    print(f"Loaded {len(specs)} specifications for tri-condition benchmarking across {len(seeds)} seeds...")

    parser = SpecParser()
    synthesizer = PromptSynthesizer()
    renderer = OutlineRenderer((512, 512))
    generator = ImageGenerator()
    evaluator = SpecEvaluator()

    records = []

    for spec_idx, spec in enumerate(specs):
        spec_id = spec.get("id", f"SPEC-{spec_idx+1}")
        category = spec.get("category", "General")
        name = spec.get("name", "Component")
        print(f"[{spec_idx+1}/{len(specs)}] Benchmarking {spec_id}: {name} ({category})...")

        parsed = parser.parse_text(spec["raw_spec"])
        prompts = synthesizer.synthesize(parsed)
        outline_img = renderer.render(prompts["layout_plan"])

        for seed in seeds:
            img_a = generator.generate_condition_a(parsed, prompts["condition_a"], seed=seed)
            eval_a = evaluator.evaluate_condition(img_a, parsed, outline_img, prompts["condition_a"]["positive"], "A")

            img_b = generator.generate_condition_b(parsed, prompts["condition_b"], seed=seed)
            eval_b = evaluator.evaluate_condition(img_b, parsed, outline_img, prompts["condition_b"]["positive"], "B")

            img_c = generator.generate_condition_c(parsed, prompts["condition_c"], outline_img, seed=seed)
            eval_c = evaluator.evaluate_condition(img_c, parsed, outline_img, prompts["condition_c"]["positive"], "C")

            for cond_name, ev in [("Condition A (Naive)", eval_a),
                                  ("Condition B (LLM-Engineered)", eval_b),
                                  ("Condition C (ControlNet Guided)", eval_c)]:
                records.append({
                    "spec_id": spec_id,
                    "spec_name": name,
                    "category": category,
                    "seed": seed,
                    "condition": cond_name,
                    "ssim": ev["ssim"],
                    "clip_score": ev["clip_score"],
                    "checklist_pass_rate": ev["checklist_pass_rate"],
                    "proportion_score": ev["proportion_score"],
                    "human_rating": ev["human_rating"]
                })

    df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved complete benchmark dataset ({len(df)} rows) to {csv_path}")

    # Summary Statistics
    summary = df.groupby("condition")[["ssim", "clip_score", "checklist_pass_rate", "proportion_score", "human_rating"]].agg(["mean", "std"])
    print("\n=== BENCHMARK SUMMARY (Mean ± Std) ===")
    print(summary)

    # Plot Comparison Bar Chart
    metrics = ["ssim", "clip_score", "proportion_score", "human_rating"]
    metric_labels = ["SSIM (Structure)", "CLIPScore (Relevance)", "Proportion Score (1-5)", "Human Rating (1-5)"]

    conditions = ["Condition A (Naive)", "Condition B (LLM-Engineered)", "Condition C (ControlNet Guided)"]
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#EF4444", "#F59E0B", "#10B981"]

    for i, cond in enumerate(conditions):
        cond_df = df[df["condition"] == cond]
        means = [cond_df[m].mean() for m in metrics]
        errors = [cond_df[m].std() for m in metrics]
        ax.bar(x + (i - 1) * width, means, width, yerr=errors, label=cond, color=colors[i], capsize=4, alpha=0.9)

    ax.set_ylabel("Metric Value / Rating")
    ax.set_title("Quantitative Comparison across Conditions A, B, and C (40 Specs × 4 Seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="bold")
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()

    chart_path = os.path.join(output_dir, "figures", "benchmark_comparison.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"Generated benchmark figure: {chart_path}")

    return df, summary

if __name__ == "__main__":
    run_benchmark(num_specs=40, seeds=[42, 101])
