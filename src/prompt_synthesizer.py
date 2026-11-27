"""
Prompt Synthesizer Module:
Translates engineering intent and dimensional ratios into technical catalog prompts
and visual layout instructions for Stable Diffusion and ControlNet.
"""

from typing import Dict, Any, Tuple

DEFAULT_NEGATIVE_PROMPT = (
    "extra parts, assembly, cluttered background, distorted rings, uneven geometry, "
    "blurry, low resolution, warped bolt holes, missing symmetry, text, logo, watermark, "
    "dimension lines, arrows, sketch artifacts, dirty surface, human hands, noisy shadows"
)

class PromptSynthesizer:
    """Generates prompt pairs and layout parameters across experimental conditions A, B, and C."""

    def __init__(self, template_path: str = None):
        self.default_negative = DEFAULT_NEGATIVE_PROMPT

    def synthesize(self, parsed_spec: Dict[str, Any]) -> Dict[str, Any]:
        """
        Produce prompt sets for:
        - Condition A (Naive prompt: raw spec directly)
        - Condition B (LLM-engineered prompt: positive + negative prompt with visual proportions)
        - Condition C (ControlNet guided prompt: structured for edge-map adherence)
        """
        raw_text = parsed_spec.get("raw_text", "industrial mechanical component")
        comp_type = parsed_spec.get("component_type", "mechanical component").replace("_", " ")
        material = parsed_spec.get("material", "machined steel")
        finish = parsed_spec.get("finish", "industrial ground")
        dims = parsed_spec.get("dimensions", {})
        proportions = parsed_spec.get("proportions", {})
        features = parsed_spec.get("features", [])

        # --- CONDITION A: Naive Baseline ---
        prompt_a = raw_text.strip()
        negative_a = ""  # Baseline has no negative prompt tuning

        # --- CONDITION B: LLM Engineered ---
        ring_prop = proportions.get("visual_ring_proportion", "concentric inner and outer rings")
        depth_prop = proportions.get("depth_profile", "standard industrial depth")
        feature_str = ", ".join(features) if features else "concentric circular edges"

        prompt_b = (
            f"studio product photo of a single {comp_type}, {finish} {material}, "
            f"{ring_prop}, {depth_prop}, featuring {feature_str}, "
            f"front three-quarter view, plain neutral light-grey studio background, "
            f"balanced softbox studio lighting, sharp edge focus, technical industrial catalog style, 8k uhd"
        )
        negative_b = self.default_negative

        # --- CONDITION C: ControlNet Structured Edge Guidance ---
        prompt_c = (
            f"ultra-crisp industrial catalog photo of a {comp_type}, {finish} {material}, "
            f"strictly matching exact CAD wireframe boundaries, {ring_prop}, "
            f"perfect circular concentricity, {feature_str}, "
            f"isolated centered presentation, studio diffuse lighting with metallic anisotropic highlights, "
            f"clean white background, photorealistic mechanical engineering fidelity"
        )
        negative_c = (
            self.default_negative + ", deviations from outline, jagged edges, asymmetric holes, double contours"
        )

        # Parametric Layout Geometry metadata for outline renderer
        layout_plan = {
            "component_type": parsed_spec.get("component_type"),
            "od": dims.get("od", 100),
            "bore": dims.get("bore", 40),
            "width": dims.get("width", dims.get("thickness", 25)),
            "pcd": dims.get("pcd", None),
            "bolt_holes": dims.get("bolt_holes", 0),
            "teeth": dims.get("teeth", 0),
            "features": features
        }

        return {
            "condition_a": {
                "name": "Naive Prompt (Raw Spec)",
                "positive": prompt_a,
                "negative": negative_a,
                "guidance_scale": 7.5,
                "use_controlnet": False
            },
            "condition_b": {
                "name": "LLM-Engineered Prompt",
                "positive": prompt_b,
                "negative": negative_b,
                "guidance_scale": 7.5,
                "use_controlnet": False
            },
            "condition_c": {
                "name": "Engineered Prompt + Parametric Outline + ControlNet",
                "positive": prompt_c,
                "negative": negative_c,
                "guidance_scale": 8.0,
                "use_controlnet": True,
                "controlnet_conditioning_scale": 0.85
            },
            "layout_plan": layout_plan
        }
