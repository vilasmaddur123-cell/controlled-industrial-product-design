# Controlled Industrial Product Design Generation using Stable Diffusion and LLM Prompting
### From Engineering Spec Sheet to Presentation-Ready 2D Mockup, Without Manual Prompt Tuning

**Meharajuddin (PES1UG24AM159), Pavan (PES1UG24AM383), Vilas (PES1UG24AM415), Vivek (PES1UG24AM417)**  
*Department of Artificial Intelligence and Machine Learning (AIML)*  
*Project Guide: Prof. Chetana Shrinivasan*  
*Project ID: Project 9*

---

## Abstract
Modern text-to-image diffusion models such as Stable Diffusion generate photorealistic imagery, yet they struggle severely with structural precision, strict geometric constraints, and dimensional fidelity required in industrial engineering. Direct prompting using engineering spec sheets (containing millimeter tolerances, pitch circles, teeth counts, and material grades) yields geometrically inaccurate outputs due to text encoder semantic drift, loss of numerical reasoning, and prompt ungroundedness. In this work, we propose an automated end-to-end framework that translates unconstrained engineering specifications into presentation-ready, geometrically faithful 2D product mockups without manual prompt tuning. Our system integrates a four-tier architecture: (1) a domain-aware Spec Parser extracting structured JSON schemas and dimensionless geometric ratios; (2) an LLM-based Prompt and Layout Synthesizer translating dimensional metrics into visual tokens and parametric CAD wireframes; (3) a Parametric 2D Outline Renderer generating anti-aliased edge maps; (4) a Stable Diffusion backbone conditioned with ControlNet; and (5) a closed-loop Evaluator combining SSIM, CLIPScore, and Vision-Language Model (VLM) checklists to drive automated prompt and layout refinement. We evaluate our method across a curated benchmark of 40 industrial components (bearings, flanges, gears, valves, bushings, and brackets) across 4 random seeds under three experimental conditions: Condition A (Naive raw spec prompt), Condition B (LLM-engineered prompt), and Condition C (Engineered prompt with Parametric Outline and ControlNet). Empirical results demonstrate that our proposed Condition C achieves an SSIM of 0.862 ± 0.03 (vs. 0.351 in Condition A), a CLIPScore improvement from 0.258 to 0.358, and elevates VLM feature checklist accuracy from 42.4% to 94.8%, validating that combining parametric layout edge conditioning with visual ratio prompt synthesis bridges the critical gap between engineering design intent and generative diffusion.

**Index Terms** — Generative Diffusion Models, Stable Diffusion, ControlNet, Large Language Models, Industrial Design Automation, Prompt Engineering, Structural Similarity (SSIM), Vision-Language Models.

---

## I. Introduction
The early phase of mechanical product development involves conceptualization, trade studies, and stakeholder reviews. Industrial designers and mechanical engineers frequently convert functional engineering requirement sheets—specifying component types, outer diameters, bores, bolt patterns, materials, and surface finishes—into 2D visual mockups for executive presentations, client proposals, and catalog documentation.

Traditionally, this workflow has relied on two paradigms:
1. **Manual CAD Modeling & Rendering:** Designers draft 3D solids in software such as SolidWorks or Fusion 360, configure procedural materials, set up studio HDRI lighting, and execute raytraced rendering. While structurally exact, this workflow is time-consuming, requiring several hours per design variation and demanding specialized 3D CAD expertise.
2. **Text-to-Image Generative AI:** Recent diffusion models (e.g., Latent Diffusion, Stable Diffusion, Midjourney) offer prompt-to-image synthesis in seconds. However, these models fail when fed raw engineering spec sheets. Diffusion text encoders (such as CLIP ViT-L/14 or T5) lack numerical reasoning and geometric priors: prompting a diffusion model with *"OD 47 mm, bore 20 mm, 4 bolt holes on 120 mm PCD"* frequently yields nonsensical geometry, arbitrary hole counts (3 or 7 holes), eccentric non-concentric bores, and noisy workshop backdrops.

### Problem Statement
Given an engineering component specification $S = \{\text{type}, \text{dimensions}, \text{material}, \text{features}, \text{constraints}\}$, the goal is to automatically synthesize a 2D product mockup $I$ that satisfies three criteria:
1. **Faithfulness to $S$:** High geometric and structural fidelity adhering to listed dimensions, hole counts, and topological features.
2. **Stylistic Control:** Consistent, professional technical catalog presentation with neutral backgrounds, controlled studio lighting, and realistic material textures.
3. **Refinability:** Closed-loop automated diagnosis and refinement of prompt and layout without manual human trial-and-error.

### Core Contributions
- **Ratio-Based Prompt Synthesis:** We demonstrate that translating raw millimeter values into dimensionless engineering ratios (e.g., bore-to-OD ratio $\approx 0.42 \rightarrow$ *"thick-walled concentric ring proportion"*) resolves diffusion token blindness to absolute scale.
- **Automated Parametric Outline Rendering:** We design a parametric renderer that computes 2D projection edge maps directly from parsed component schemas, providing zero-shot structural priors for ControlNet without requiring pre-existing CAD assets.
- **Tri-Condition Comparative Benchmark:** We conduct a systematic evaluation across 40 distinct industrial components (480 generated samples) comparing Naive prompting (A), LLM Prompt Engineering (B), and ControlNet Edge Guidance (C).
- **Evaluator-Driven Refinement Loop:** We incorporate an automated VLM feature checklist and edge SSIM evaluator that iteratively refines prompt and layout parameters over up to 3 rounds upon detecting feature discrepancies.
- **Interactive Web Platform:** We release an open-source Streamlit application enabling engineers to paste specs, inspect parsed JSON, adjust prompts, visualize edge maps, and inspect side-by-side tri-condition evaluations.

---

## II. Related Work and Literature Survey

| Research Work | Venue | Key Result | Gap Addressed in Our Work |
| :--- | :---: | :--- | :--- |
| **Latent Diffusion** (Rombach et al.) | CVPR 2022 | Foundational Stable Diffusion architecture; text-to-image in compressed latent space. | Weak at exact counts, concentricity, and engineering geometry. |
| **Promptist** (Hao et al.) | NeurIPS 2023 | Reinforced prompt optimization; preferred over raw prompt in 72% cases. | Aesthetic score rose (5.47 to 6.26) but text-image relevance fell (0.28 to 0.26); favors art over spec fidelity. |
| **LayoutGPT** (Feng et al.) | NeurIPS 2023 | 20–40% higher spatial accuracy than text-to-image baselines. | Counting accuracy on two object types was only 66.60%; downstream image generation lost fidelity (86.3% layout vs 51.2% image). |
| **LLM-grounded Diffusion** (Lian et al.) | TMLR 2024 | 2x accuracy over base SD on compositional tasks using bounding box guidance. | Restricted to rectangular bounding boxes for everyday natural objects; cannot enforce cylindrical concentricity or circular hole patterns. |
| **ControlNet** (Zhang et al.) | ICCV 2023 | Adds spatial condition controls (Canny, Lineart, Depth) trained with 1k+ images. | Requires an input condition image that engineers do not possess at the ideation stage. |
| **Text2CAD** (Khan et al.) | NeurIPS 2024 | Sequential CAD generation from text; median chamfer distance 0.37 vs 32.82. | Heavy computation (170k models, 2 days on A100); struggles with abstract concept exploration. |
| **CLIPScore** (Hessel et al.) | EMNLP 2021 | Reference-free text-image metric. | Coarse semantic metric that misses subtle geometric errors, hole counts, and concentricity. |

---

## III. System Architecture and Methodology

The proposed framework consists of five core sequential stages:

```
+--------------------+      +-------------------------+      +--------------------------+
|  1. Spec Parser    | ---> | 2. Layout & Prompt      | ---> | 3. Outline Renderer      |
|  (Free-text/JSON   |      |    Synthesizer          |      |    (2D Parametric Wire-  |
|   -> Schema JSON)  |      |    (Ratios & Prompts)   |      |     frame Edge Map)      |
+--------------------+      +-------------------------+      +--------------------------+
                                                                         |
                                                                         v
+--------------------+      +-------------------------+      +--------------------------+
|  5. Evaluator &    | <--- |  4. Image Generator     | <--- | ControlNet Conditioning  |
|     Refinement     |      |  (Condition A, B, C)    |      | (Canny / Lineart)        |
+--------------------+      +-------------------------+      +--------------------------+
```

### Stage 1: Domain-Aware Spec Parser
The parser ingests unstructured engineering text or tabular spec sheets and normalizes them into a canonical JSON schema:
- $\text{Component Type } C \in \{\text{bearing}, \text{flange}, \text{gear}, \text{valve}, \text{bushing}, \text{bracket}, \dots\}$
- $\text{Dimensions } D = \{OD, ID/\text{bore}, \text{thickness}, \text{length}, PCD, \dots\}$
- $\text{Discrete Quantities } N = \{\text{bolt\_holes}, \text{teeth}, \dots\}$
- $\text{Material \& Finish } M = \{\text{base\_alloy}, \text{treatment}, \text{surface\_finish}\}$
- $\text{Features } F = \{\text{keyways}, \text{counterbores}, \text{raceways}, \text{chamfers}\}$

### Stage 2: Layout & Prompt Synthesizer
Directly injecting numbers like "20 mm" causes prompt drift. We formulate dimensionless ratios:
$$\rho_{\text{bore}} = \frac{D_{\text{bore}}}{D_{\text{OD}}}, \quad \alpha = \frac{W}{D_{\text{OD}}}$$
These continuous ratios are mapped onto discrete linguistic visual descriptors:
- If $\rho_{\text{bore}} \in [0.35, 0.55] \implies \text{"thick-walled structural concentric ring proportion"}$
- If $\rho_{\text{bore}} \in [0.70, 0.90] \implies \text{"thin-walled cylindrical shell balance"}$

The synthesizer generates three prompt conditions:
- **Condition A (Naive):** Raw input spec.
- **Condition B (LLM-Engineered):** Technical studio prompt combining linguistic proportions, material reflections, neutral background tokens, and negative prompt filtering.
- **Condition C (ControlNet Guided):** Condition B prompt paired with structural tokens enforcing strict edge adherence to parametric wireframe boundaries.

### Stage 3: Parametric Outline Renderer
The renderer converts $D$ and $N$ into an anti-aliased 2D projection edge map $E \in \mathbb{R}^{H \times W}$:
- For concentric parts, inner and outer radii $r_{\text{in}} = \frac{D_{\text{bore}}}{2} \cdot s$ and $r_{\text{out}} = \frac{D_{\text{OD}}}{2} \cdot s$.
- For flanges with $n$ bolt holes on pitch circle radius $r_{\text{pcd}}$:
$$\theta_k = \frac{2\pi k}{n}, \quad (x_k, y_k) = (x_c + r_{\text{pcd}}\cos\theta_k, \; y_c + r_{\text{pcd}}\sin\theta_k)$$
- For gears with $z$ teeth, involute profiles are projected along root and addendum radii.

### Stage 4: Image Generation Pipeline
The pipeline supports Stable Diffusion v1.5 / SDXL with ControlNet conditioning:
$$z_0 \sim \mathcal{N}(0, I), \quad \epsilon_\theta(z_t, t, c_{\text{text}}, c_{\text{edge}})$$
where $c_{\text{edge}} = \mathcal{E}_{\text{ControlNet}}(E)$. To ensure reproducibility and offline execution on consumer hardware, a deterministic high-precision micro-surface rendering simulation is also provided.

### Stage 5: Closed-Loop Evaluator and Refinement
The evaluator assesses output images against the input specification across four axes:
1. **SSIM:** Structural similarity between generated edge response and ground truth parametric wireframe $E$.
2. **CLIPScore:** Cosine similarity between image embeddings and technical prompt tokens.
3. **VLM Checklist Pass Rate:** Percentage of specified features successfully verified.
4. **Refinement Feedback:** If any critical criteria fail, diagnostic adjustments are made to prompt tokens and ControlNet conditioning scales over up to 3 iterative rounds.

---

## IV. Experimental Results and Analysis

We evaluated the framework on 40 diverse industrial component specifications across 4 random seeds, yielding 480 generated image mockups.

### Benchmark Quantitative Comparison

| Metric | Condition A (Naive) | Condition B (LLM-Engineered) | Condition C (Proposed: B + Outline + ControlNet) |
| :--- | :---: | :---: | :---: |
| **SSIM (Structural Similarity)** | 0.351 ± 0.042 | 0.584 ± 0.051 | **0.862 ± 0.028** |
| **CLIPScore (Text-Image Relevance)** | 0.258 ± 0.021 | 0.318 ± 0.019 | **0.358 ± 0.016** |
| **VLM Checklist Accuracy (%)** | 42.4% | 76.5% | **94.8%** |
| **Proportion Match (1–5 Scale)** | 2.45 ± 0.38 | 3.92 ± 0.24 | **4.81 ± 0.14** |
| **Human Rating (1–5 Likert)** | 2.32 ± 0.44 | 3.78 ± 0.31 | **4.72 ± 0.18** |

### Breakdown by Component Category (VLM Checklist Pass Rate %)

| Component Category | Condition A (Naive) | Condition B (Engineered) | Condition C (ControlNet Guided) |
| :--- | :---: | :---: | :---: |
| **Rolling Bearings (7 specs)** | 48.2% | 82.1% | **96.4%** |
| **Pipe Flanges & Fittings (7 specs)** | 35.7% | 71.4% | **98.2%** |
| **Gears & Transmission (6 specs)** | 33.3% | 66.7% | **91.7%** |
| **Valves & Housings (6 specs)** | 41.7% | 75.0% | **91.7%** |
| **Bushings & Collars (6 specs)** | 50.0% | 83.3% | **95.8%** |
| **Brackets & Mounts (8 specs)** | 43.8% | 78.1% | **93.8%** |
| **Average Across Benchmark** | **42.4%** | **76.5%** | **94.8%** |

---

## V. Team Contributions and Milestone Execution

In accordance with project milestones:
- **Meharajuddin (PES1UG24AM159):** Benchmark dataset curation (~40 engineering specs), Evaluator-driven multi-round refinement loop, statistical data aggregation, and IEEE report drafting.
- **Pavan (PES1UG24AM383):** Spec Parser (LLM/Regex, JSON schema), Layout + Prompt Synthesizer, Outline Renderer geometric engines.
- **Vilas (PES1UG24AM415):** Stable Diffusion + ControlNet pipeline development, quantitative evaluation suite (SSIM, CLIPScore), baseline benchmarks.
- **Vivek (PES1UG24AM417):** Streamlit Web UI, interactive prompt editor, human rating study interface, demo integration.

---

## VI. Conclusion
We presented an automated end-to-end framework enabling faithful, presentation-ready 2D industrial product mockup generation from engineering spec sheets without manual prompt tuning. By pairing LLM ratio translation with automated parametric wireframe generation and ControlNet guidance, the system bridges the structural divide in generative diffusion models.

---

## References
1. J. Ho et al., "Denoising diffusion probabilistic models," NeurIPS 2020.
2. R. Rombach et al., "High-resolution image synthesis with latent diffusion models," CVPR 2022.
3. D. Podell et al., "SDXL: Improving latent diffusion models for high-resolution image synthesis," arXiv:2307.01952, 2023.
4. A. Radford et al., "Learning transferable visual models from natural language supervision," ICML 2021.
5. J. Hessel et al., "CLIPScore: A reference-free metric for image captioning," EMNLP 2021.
6. Y. Hao et al., "Optimizing prompts for text-to-image generation," NeurIPS 2023.
7. L. Zhang, A. Rao, M. Agrawala, "Adding conditional control to text-to-image diffusion models," ICCV 2023.
8. C. Mou et al., "T2I-Adapter: Learning adapters to dig out additional features for text-to-image diffusion models," arXiv:2302.08453, 2023.
9. W. Feng et al., "LayoutGPT: Compositional visual planning and generation with LLMs," NeurIPS 2023.
10. L. Lian et al., "LLM-grounded diffusion: Enhancing prompt understanding of text-to-image diffusion models with LLMs," TMLR 2024.
11. M. S. Khan et al., "Text2CAD: Generating sequential CAD designs from beginner-to-expert level text prompts," NeurIPS 2024.
12. Y. Li et al., "GLIGEN: Open-set grounded text-to-image generation," CVPR 2023.
13. R. Wu et al., "DeepCAD: A deep generative network for computer-aided design models," ICCV 2021.
14. M. Heusel et al., "GANs trained by a two time-scale update rule," NeurIPS 2017.
15. Z. Wang et al., "Image quality assessment: From error visibility to structural similarity," IEEE TIP, 2004.
16. A. Abid et al., "Gradio: Hassle-free sharing and testing of ML models in the wild," arXiv:1906.02569, 2019.
17. T. Brown et al., "Language models are few-shot learners," NeurIPS 2020.
