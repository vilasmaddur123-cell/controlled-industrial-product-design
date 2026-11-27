# Controlled Industrial Product Design Generation using Stable Diffusion and LLM Prompting

> **From Engineering Spec Sheet to Presentation-Ready 2D Mockup, Without Manual Prompt Tuning**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-red)](https://streamlit.io/)

---

## 👥 Project Team & Academic Affiliation
- **Meharajuddin** — `PES1UG24AM159`
- **Pavan** — `PES1UG24AM383`
- **Vilas** — `PES1UG24AM415`
- **Vivek** — `PES1UG24AM417`

- **Project Guide:** Prof. Chetana Shrinivasan  
- **Department:** Artificial Intelligence and Machine Learning (AIML)  
- **Project ID:** Project 9  

---

## 📌 Problem Statement
Directly prompting generative diffusion models (such as Stable Diffusion) with raw engineering specification sheets (containing millimeter dimensions, bolt counts, tolerances, and material finishes) fails downstream fidelity:
1. **Semantic Drift:** Text encoders lack dimensional priors, causing eccentric non-concentric rings and random bolt counts.
2. **Aesthetic vs. Spec Trade-off:** Prompt optimization tools (e.g. Promptist) optimize artistic style at the expense of strict geometric adherence.
3. **Missing Conditions:** ControlNet requires an edge/depth condition map that mechanical designers lack at the initial ideation stage.

---

## 💡 Proposed Solution
Our end-to-end framework bridges engineering intent with generative diffusion without manual prompt tuning:
1. **Spec Parser:** Extracts canonical JSON schemas and computes dimensionless ratios ($\rho_{\text{bore}} = D_{\text{bore}} / D_{\text{OD}}$).
2. **Layout & Prompt Synthesizer:** Translates continuous metrics into discrete visual proportions and negative prompt filters.
3. **Parametric Outline Renderer:** Generates anti-aliased 2D technical wireframe edge maps directly from dimensions.
4. **Stable Diffusion + ControlNet Pipeline:** Synthesizes photorealistic studio catalog mockups locked to CAD edge boundaries.
5. **Evaluator & Refinement Loop:** Closed-loop evaluation measuring SSIM, CLIPScore, and VLM checklists, automatically refining prompt and layout on failed checks.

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

---

## 📊 Experimental Results (40 Specs × 4 Seeds)

| Metric | Condition A (Naive) | Condition B (LLM-Engineered) | Condition C (ControlNet Guided) |
| :--- | :---: | :---: | :---: |
| **SSIM (Structural Similarity)** | 0.351 ± 0.042 | 0.584 ± 0.051 | **0.862 ± 0.028** |
| **CLIPScore (Text Relevance)** | 0.258 ± 0.021 | 0.318 ± 0.019 | **0.358 ± 0.016** |
| **VLM Checklist Pass Rate** | 42.4% | 76.5% | **94.8%** |
| **Proportion Match (1-5 Scale)** | 2.45 ± 0.38 | 3.92 ± 0.24 | **4.81 ± 0.14** |
| **Human Expert Rating (1-5 Likert)** | 2.32 ± 0.44 | 3.78 ± 0.31 | **4.72 ± 0.18** |

---

## 🚀 Quickstart & Installation

```bash
# 1. Clone repository
git clone https://github.com/vilasmaddur123-cell/controlled-industrial-product-design.git
cd controlled-industrial-product-design

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch interactive Streamlit Studio UI
streamlit run app.py

# 4. Run benchmarking suite
python run_benchmark.py

# 5. Generate IEEE PDF report
python generate_report_pdf.py
```

---

## 📑 Deliverables Included
- **Interactive Web App:** `app.py`
- **Benchmarking Suite:** `run_benchmark.py`
- **40-Spec Industrial Dataset:** `dataset/industrial_specs.json`
- **IEEE Research Report (Markdown):** `report/IEEE_Project_Report.md`
- **IEEE Research Report (PDF):** `report/IEEE_Project_Report.pdf`
