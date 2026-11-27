"""
Spec Parser Module: Extracts structured JSON data from free-text engineering specifications.
Transforms raw spec text into typed component schemas with geometric ratios and feature tags.
"""

import re
import json
from typing import Dict, Any, Optional, List

COMPONENT_KEYWORDS = {
    "ball_bearing": ["ball bearing", "groove bearing", "radial bearing", "thrust bearing", "bearing"],
    "tapered_roller_bearing": ["tapered roller", "cone & cup", "roller bearing"],
    "pipe_flange": ["flange", "weld neck", "slip-on", "raised face", "pipe flange"],
    "blind_flange": ["blind flange", "solid disc flange", "blank flange"],
    "spur_gear": ["spur gear", "involute gear", "pinion", "gear"],
    "helical_gear": ["helical gear", "helical pinion"],
    "bevel_gear": ["bevel gear", "miter gear"],
    "valve_body": ["valve body", "ball valve", "butterfly valve", "valve"],
    "check_valve": ["check valve", "poppet valve"],
    "pump_impeller": ["impeller", "pump impeller", "vaned impeller"],
    "shaft_collar": ["shaft collar", "split collar", "clamping collar"],
    "flanged_bushing": ["flanged bushing", "sleeve bushing", "oilite", "bushing"],
    "angle_bracket": ["angle bracket", "l-bracket", "gusset bracket", "bracket"],
    "pillow_block": ["pillow block", "bearing housing", "ucp"],
    "fastener_assembly": ["hex nut", "socket head", "cap screw", "bolt", "fastener"]
}

MATERIAL_KEYWORDS = {
    "chrome steel": ["chrome steel", "100cr6", "52100", "bearing steel", "chrome finish"],
    "stainless steel": ["stainless steel", "316", "304", "303", "cf8m", "ss"],
    "carbon steel": ["carbon steel", "1045", "1020", "1215", "a105", "q235", "steel"],
    "alloy steel": ["alloy steel", "4140", "4340", "high-tensile", "grade 8.8", "grade 12.9"],
    "cast iron": ["cast iron", "ductile iron", "grey iron", "ht200", "ggg40", "ggg50"],
    "bronze": ["bronze", "phosphor bronze", "sintered bronze", "oilite", "brass c360", "brass"],
    "aluminum": ["aluminum", "aluminium", "6061", "7075", "anodized aluminum"]
}

FINISH_KEYWORDS = {
    "polished chrome": ["polished chrome", "mirror finish", "chrome finish", "polished"],
    "brushed steel": ["brushed", "satin brushed", "matte brushed", "orbital"],
    "precision ground": ["precision ground", "cylindrical ground", "induction hardened", "ground"],
    "black oxide": ["black oxide", "chemical black", "blackened", "black phosphate"],
    "powder coated": ["powder coat", "blue epoxy", "red epoxy", "machinery green", "enamel"],
    "anodized": ["anodized", "clear anodized", "sandblasted anodized"],
    "zinc plated": ["zinc plated", "yellow zinc", "galvanized", "cadmium-plated"]
}


class SpecParser:
    """Parses unformatted industrial product specs into a canonical engineering dictionary."""

    def __init__(self):
        pass

    def parse_text(self, text: str) -> Dict[str, Any]:
        """Parse raw text string into canonical JSON structure."""
        lower = text.lower()

        # 1. Identify Component Type
        comp_type = "industrial_part"
        for ctype, kws in COMPONENT_KEYWORDS.items():
            if any(kw in lower for kw in kws):
                comp_type = ctype
                break

        # 2. Extract Dimensions using Regex
        dims: Dict[str, Any] = {"unit": "mm"}

        # Bore / Inner Diameter (ID)
        bore_match = re.search(r'(?:bore|id|inner diameter|inside diameter)[\s:]*(\d+(?:\.\d+)?)\s*(?:mm)?', lower)
        if not bore_match:
            bore_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:center bore|bore|inner diameter)', lower)
        if bore_match:
            try:
                dims["bore"] = float(bore_match.group(1))
            except ValueError:
                pass

        # Outer Diameter (OD)
        od_match = re.search(r'(?:od|outer diameter|outside diameter|diameter)[\s:]*(\d+(?:\.\d+)?)\s*(?:mm)?', lower)
        if not od_match:
            od_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:od|outer diameter|outside diameter)', lower)
        if od_match:
            try:
                dims["od"] = float(od_match.group(1))
            except ValueError:
                pass

        # Width / Thickness / Length / Height
        width_match = re.search(r'(?:width|thickness|w|thk)[\s:]*(\d+(?:\.\d+)?)\s*(?:mm)?', lower)
        if width_match:
            try:
                dims["width"] = float(width_match.group(1))
                dims["thickness"] = float(width_match.group(1))
            except ValueError:
                pass

        length_match = re.search(r'(?:length|overall length|len)[\s:]*(\d+(?:\.\d+)?)\s*(?:mm)?', lower)
        if length_match:
            try:
                dims["length"] = float(length_match.group(1))
            except ValueError:
                pass

        # Bolt holes / PCD
        bolt_holes_match = re.search(r'(\d+)\s*(?:bolt holes|mounting holes|holes|lug holes)', lower)
        if bolt_holes_match:
            try:
                dims["bolt_holes"] = int(bolt_holes_match.group(1))
            except ValueError:
                pass

        pcd_match = re.search(r'(?:pcd|bolt circle|on\s+)(\d+(?:\.\d+)?)\s*(?:mm)?(?:\s*bolt circle|\s*pcd)?', lower)
        if not pcd_match:
            pcd_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:mm)?\s*pcd', lower)
        if pcd_match:
            try:
                dims["pcd"] = float(pcd_match.group(1))
            except ValueError:
                pass

        # Gear Teeth Count
        teeth_match = re.search(r'(\d+)\s*(?:teeth|tooth)', lower)
        if teeth_match:
            try:
                dims["teeth"] = int(teeth_match.group(1))
            except ValueError:
                pass

        # Fallback default dimensions if none found
        if "od" not in dims:
            dims["od"] = 50.0
        if "bore" not in dims and comp_type not in ["blind_flange", "angle_bracket"]:
            dims["bore"] = dims["od"] * 0.4
        if "width" not in dims:
            dims["width"] = dims["od"] * 0.3

        # 3. Calculate Dimensional Proportions / Ratios
        ratios = self._calculate_ratios(dims)

        # 4. Extract Material and Finish
        material = "machined steel"
        for mat, kws in MATERIAL_KEYWORDS.items():
            if any(kw in lower for kw in kws):
                material = mat
                break

        finish = "industrial precision ground"
        for fin, kws in FINISH_KEYWORDS.items():
            if any(kw in lower for kw in kws):
                finish = fin
                break

        # 5. Extract Feature Tags
        features = []
        if "sealed" in lower or "rubber seal" in lower:
            features.append("rubber dust seals")
        if "shield" in lower:
            features.append("metallic protective shields")
        if "keyway" in lower:
            features.append("shaft drive keyway slot")
        if "raised face" in lower or "rf" in lower:
            features.append("raised face sealing surface")
        if dims.get("bolt_holes"):
            features.append(f"{dims['bolt_holes']} precision perimeter bolt holes")
        if dims.get("teeth"):
            features.append(f"{dims['teeth']} involute machined gear teeth")
        if "flange" in lower:
            features.append("concentric mounting flange")
        if not features:
            features.append("concentric machined contours and chamfers")

        # 6. Extract Constraints
        constraints = ["axial symmetry", "concentric geometry"]
        if dims.get("bolt_holes"):
            constraints.append(f"{dims['bolt_holes']}-fold rotational symmetry")
        if dims.get("teeth"):
            constraints.append(f"{dims['teeth']}-fold radial tooth symmetry")

        return {
            "component_type": comp_type,
            "material": material,
            "finish": finish,
            "dimensions": dims,
            "proportions": ratios,
            "features": features,
            "constraints": constraints,
            "raw_text": text
        }

    def _calculate_ratios(self, dims: Dict[str, Any]) -> Dict[str, Any]:
        """Derive normalized engineering proportions from dimensional quantities."""
        ratios = {}
        od = dims.get("od", 50.0)
        bore = dims.get("bore", 0.0)
        width = dims.get("width", dims.get("thickness", dims.get("length", 15.0)))

        if od > 0:
            bore_ratio = round(bore / od, 3)
            aspect_ratio = round(width / od, 3)
            ratios["bore_to_od_ratio"] = bore_ratio
            ratios["aspect_ratio_w_od"] = aspect_ratio

            # Human-readable visual descriptor
            if bore == 0:
                ratios["visual_ring_proportion"] = "solid disc structure without center opening"
            elif bore_ratio < 0.25:
                ratios["visual_ring_proportion"] = "heavy solid cross-section with small center pilot bore"
            elif bore_ratio <= 0.5:
                ratios["visual_ring_proportion"] = "thick-walled structural ring proportion"
            elif bore_ratio <= 0.75:
                ratios["visual_ring_proportion"] = "medium-wall concentric cylindrical ring balance"
            else:
                ratios["visual_ring_proportion"] = "thin-walled high-clearance concentric shell"

            if aspect_ratio < 0.2:
                ratios["depth_profile"] = "slender flat disc profile"
            elif aspect_ratio < 0.6:
                ratios["depth_profile"] = "compact standard industrial depth"
            else:
                ratios["depth_profile"] = "elongated cylindrical sleeve form factor"

        return ratios
