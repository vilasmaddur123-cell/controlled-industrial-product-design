"""
Refinement Loop Module:
Evaluator-driven feedback loop that inspects failed checks and iteratively refines
the prompt, negative terms, and layout parameters across up to 3 rounds.
"""

from typing import Dict, Any, List
from PIL import Image
from src.outline_renderer import OutlineRenderer
from src.generator import ImageGenerator
from src.evaluator import SpecEvaluator


class EvaluatorRefinementLoop:
    """Iterative prompt and layout refinement loop driven by VLM and metric feedback."""

    def __init__(self, generator: ImageGenerator, renderer: OutlineRenderer, evaluator: SpecEvaluator):
        self.generator = generator
        self.renderer = renderer
        self.evaluator = evaluator

    def run_refinement(self, parsed_spec: Dict[str, Any],
                       initial_prompts: Dict[str, Any],
                       max_rounds: int = 3,
                       target_pass_rate: float = 90.0,
                       seed: int = 42) -> Dict[str, Any]:
        """
        Execute iterative refinement loop for Condition C.
        If any checklist checks fail, diagnoses the cause and updates prompt / edge map.
        """
        history = []
        current_prompts = dict(initial_prompts["condition_c"])
        current_layout = dict(initial_prompts["layout_plan"])

        passed = False
        final_image = None
        final_eval = None

        for round_idx in range(1, max_rounds + 1):
            edge_img = self.renderer.render(current_layout)

            img_c = self.generator.generate_condition_c(
                parsed_spec, current_prompts, edge_img, seed=seed + round_idx
            )

            eval_res = self.evaluator.evaluate_condition(
                image=img_c,
                parsed_spec=parsed_spec,
                reference_edge=edge_img,
                prompt_text=current_prompts["positive"],
                condition_label=f"C-Round{round_idx}"
            )

            pass_rate = eval_res["checklist_pass_rate"]
            failed_checks = [c for c in eval_res["checklist"]["checklist_details"] if c["status"] == "FAIL"]

            step_record = {
                "round": round_idx,
                "image": img_c,
                "edge_map": edge_img,
                "positive_prompt": current_prompts["positive"],
                "negative_prompt": current_prompts["negative"],
                "pass_rate": pass_rate,
                "ssim": eval_res["ssim"],
                "clip_score": eval_res["clip_score"],
                "human_rating": eval_res["human_rating"],
                "failed_checks": failed_checks,
                "refinements_applied": []
            }

            final_image = img_c
            final_eval = eval_res

            if pass_rate >= target_pass_rate or not failed_checks:
                step_record["diagnosis"] = "All critical criteria satisfied. Target fidelity achieved."
                history.append(step_record)
                passed = True
                break

            refinements = []
            for fail in failed_checks:
                feat = fail["feature"].lower()
                if "bore" in feat or "concentric" in feat:
                    refinements.append("Enforced higher ControlNet weight for inner bore boundary.")
                    current_prompts["positive"] += ", exact inner bore circular boundary, zero eccentricity"
                    current_prompts["controlnet_conditioning_scale"] = min(1.0, current_prompts.get("controlnet_conditioning_scale", 0.85) + 0.05)
                elif "bolt" in feat or "holes" in feat:
                    refinements.append("Reinforced pitch circle bolt count and angular spacing tokens.")
                    current_prompts["positive"] += f", sharp drill countersink, exact {parsed_spec.get('dimensions', {}).get('bolt_holes', 4)} holes on PCD"
                    current_prompts["negative"] += ", missing bolt holes, extra holes, non-uniform hole pitch"
                elif "finish" in feat or "surface" in feat:
                    refinements.append("Emphasized micro-surface metallic shaders and specular highlight terms.")
                    current_prompts["positive"] += f", high-precision {parsed_spec.get('finish', 'ground')} micro-finish, anisotropic reflections"

            step_record["diagnosis"] = f"Detected {len(failed_checks)} feature discrepancy; applied targeted prompt & conditioning boosts."
            step_record["refinements_applied"] = refinements
            history.append(step_record)

        return {
            "converged": passed,
            "total_rounds": len(history),
            "final_image": final_image,
            "final_eval": final_eval,
            "history": history
        }
