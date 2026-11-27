"""
Parametric Outline Renderer Module:
Renders high-precision 2D edge maps from parsed dimensional layouts.
Provides structural conditioning images for ControlNet.
"""

import math
from typing import Dict, Any, Tuple
from PIL import Image, ImageDraw


class OutlineRenderer:
    """Renders 2D parametric technical line-art edge maps for industrial components."""

    def __init__(self, canvas_size: Tuple[int, int] = (512, 512)):
        self.width, self.height = canvas_size
        self.center = (self.width // 2, self.height // 2)

    def render(self, layout_plan: Dict[str, Any], invert: bool = False) -> Image.Image:
        """
        Render a parametric outline image.
        ControlNet Canny/Lineart typically expects white edges on black background.
        If invert=True, returns black edges on white background.
        """
        bg_color = (255, 255, 255) if invert else (0, 0, 0)
        fg_color = (0, 0, 0) if invert else (255, 255, 255)
        accent_color = (120, 120, 120) if invert else (180, 180, 180)

        img = Image.new("RGB", (self.width, self.height), bg_color)
        draw = ImageDraw.Draw(img)

        cx, cy = self.center
        comp_type = layout_plan.get("component_type", "ball_bearing")
        od = float(layout_plan.get("od", 100))
        bore = float(layout_plan.get("bore", 40))
        pcd = layout_plan.get("pcd")
        bolt_holes = int(layout_plan.get("bolt_holes") or 0)
        teeth = int(layout_plan.get("teeth") or 0)

        # Scale geometry to fit within canvas with 20% margin
        max_dim = max(od, 1.0)
        scale = (self.width * 0.78) / (2.0 * (max_dim / 2.0))
        r_outer = (od / 2.0) * scale
        r_inner = (bore / 2.0) * scale if bore > 0 else 0

        # Draw specific component types
        if "gear" in comp_type:
            self._draw_gear(draw, cx, cy, r_outer, r_inner, teeth or 24, fg_color, accent_color)
        elif "flange" in comp_type:
            pcd_r = (float(pcd) / 2.0 * scale) if pcd else (r_outer * 0.75)
            self._draw_flange(draw, cx, cy, r_outer, r_inner, pcd_r, bolt_holes or 4, fg_color, accent_color)
        elif "bearing" in comp_type:
            self._draw_bearing(draw, cx, cy, r_outer, r_inner, fg_color, accent_color)
        elif "bushing" in comp_type or "collar" in comp_type:
            self._draw_bushing_collar(draw, cx, cy, r_outer, r_inner, fg_color, accent_color)
        elif "valve" in comp_type:
            self._draw_valve(draw, cx, cy, r_outer, r_inner, fg_color, accent_color)
        elif "bracket" in comp_type or "mount" in comp_type:
            self._draw_bracket(draw, cx, cy, r_outer, r_inner, fg_color, accent_color)
        else:
            # Generic concentric industrial profile
            self._draw_concentric(draw, cx, cy, r_outer, r_inner, fg_color, accent_color)

        return img

    def _draw_bearing(self, draw: ImageDraw.ImageDraw, cx: int, cy: int,
                      r_out: float, r_in: float, fg, accent):
        """Draw concentric inner/outer rings and ball raceway."""
        draw.ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], outline=fg, width=3)
        r_out_groove = r_out * 0.88
        draw.ellipse([cx - r_out_groove, cy - r_out_groove, cx + r_out_groove, cy + r_out_groove],
                     outline=accent, width=2)

        # Inner ring
        if r_in > 0 and r_in < r_out:
            draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=fg, width=3)
            gap = r_out - r_in
            if gap > 10:
                r_out_g = r_out - (gap * 0.20)
                r_in_g = r_in + (gap * 0.20)
                draw.ellipse([cx - r_out_g, cy - r_out_g, cx + r_out_g, cy + r_out_g], outline=accent, width=1)
                draw.ellipse([cx - r_in_g, cy - r_in_g, cx + r_in_g, cy + r_in_g], outline=accent, width=1)
                r_raceway = (r_out_g + r_in_g) / 2.0
                ball_r = max(2.0, (r_out_g - r_in_g) * 0.36)
                num_balls = 8
                for i in range(num_balls):
                    angle = (2 * math.pi / num_balls) * i
                    bx = cx + r_raceway * math.cos(angle)
                    by = cy + r_raceway * math.sin(angle)
                    draw.ellipse([bx - ball_r, by - ball_r, bx + ball_r, by + ball_r], outline=fg, width=2)

    def _draw_flange(self, draw: ImageDraw.ImageDraw, cx: int, cy: int,
                     r_out: float, r_in: float, pcd_r: float, holes: int, fg, accent):
        """Draw pipe flange with PCD and circular bolt holes."""
        draw.ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], outline=fg, width=3)

        # Raised face concentric step
        r_rf = (r_out + pcd_r) / 2.0
        draw.ellipse([cx - r_rf, cy - r_rf, cx + r_rf, cy + r_rf], outline=accent, width=1)

        # Center bore
        if r_in > 0:
            draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=fg, width=3)
            draw.ellipse([cx - (r_in * 1.1), cy - (r_in * 1.1), cx + (r_in * 1.1), cy + (r_in * 1.1)],
                         outline=accent, width=1)

        # Bolt holes on pitch circle
        hole_radius = max(3.0, (r_out - pcd_r) * 0.35)
        for i in range(holes):
            angle = (2 * math.pi / holes) * i
            hx = cx + pcd_r * math.cos(angle)
            hy = cy + pcd_r * math.sin(angle)
            draw.ellipse([hx - hole_radius, hy - hole_radius, hx + hole_radius, hy + hole_radius],
                         outline=fg, width=2)

    def _draw_gear(self, draw: ImageDraw.ImageDraw, cx: int, cy: int,
                   r_out: float, r_in: float, num_teeth: int, fg, accent):
        """Draw gear teeth along root and addendum pitch circles."""
        r_root = r_out * 0.84
        tooth_pts = []
        for i in range(num_teeth):
            angle_center = (2 * math.pi / num_teeth) * i
            half_step = (math.pi / num_teeth) * 0.45

            a1 = angle_center - half_step
            a2 = angle_center - (half_step * 0.5)
            a3 = angle_center + (half_step * 0.5)
            a4 = angle_center + half_step

            p1 = (cx + r_root * math.cos(a1), cy + r_root * math.sin(a1))
            p2 = (cx + r_out * math.cos(a2), cy + r_out * math.sin(a2))
            p3 = (cx + r_out * math.cos(a3), cy + r_out * math.sin(a3))
            p4 = (cx + r_root * math.cos(a4), cy + r_root * math.sin(a4))

            tooth_pts.extend([p1, p2, p3, p4])

        if len(tooth_pts) > 2:
            draw.polygon(tooth_pts, outline=fg)

        # Gear hub and bore
        draw.ellipse([cx - (r_out * 0.5), cy - (r_out * 0.5), cx + (r_out * 0.5), cy + (r_out * 0.5)],
                     outline=accent, width=2)
        if r_in > 0:
            draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=fg, width=3)
            # Keyway slot
            kw_w = r_in * 0.3
            kw_h = r_in * 0.3
            draw.rectangle([cx - kw_w / 2, cy - r_in - kw_h, cx + kw_w / 2, cy - r_in + 2], outline=fg, width=2)

    def _draw_bushing_collar(self, draw: ImageDraw.ImageDraw, cx: int, cy: int,
                             r_out: float, r_in: float, fg, accent):
        """Draw split collar / flanged bushing profile."""
        draw.ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], outline=fg, width=3)
        if r_in > 0:
            draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=fg, width=3)

        # Split slit
        slit_w = 4
        draw.line([cx + r_in, cy, cx + r_out, cy], fill=fg, width=slit_w)
        # Clamp screw hole representation
        cs_cx = cx + (r_in + r_out) / 2.0
        draw.ellipse([cs_cx - 8, cy - 18, cs_cx + 8, cy - 2], outline=accent, width=2)

    def _draw_valve(self, draw: ImageDraw.ImageDraw, cx: int, cy: int,
                    r_out: float, r_in: float, fg, accent):
        """Draw valve body profile and circular flange ports."""
        r_sph = r_out * 0.75
        draw.ellipse([cx - r_sph, cy - r_sph, cx + r_sph, cy + r_sph], outline=fg, width=3)
        port_w = r_out * 0.45
        draw.rectangle([cx - r_out, cy - port_w, cx + r_out, cy + port_w], outline=fg, width=2)
        if r_in > 0:
            draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=accent, width=2)
        draw.rectangle([cx - 20, cy - r_out - 15, cx + 20, cy - r_sph], outline=fg, width=2)

    def _draw_bracket(self, draw: ImageDraw.ImageDraw, cx: int, cy: int,
                      r_out: float, r_in: float, fg, accent):
        """Draw mounting bracket with holes and slots."""
        box_half = r_out * 0.88
        draw.rectangle([cx - box_half, cy - box_half, cx + box_half, cy + box_half], outline=fg, width=3)
        if r_in > 0:
            draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=fg, width=2)
        hole_r = 10
        corner_offset = box_half * 0.7
        for ox in [-corner_offset, corner_offset]:
            for oy in [-corner_offset, corner_offset]:
                draw.ellipse([cx + ox - hole_r, cy + oy - hole_r, cx + ox + hole_r, cy + oy + hole_r],
                             outline=fg, width=2)

    def _draw_concentric(self, draw: ImageDraw.ImageDraw, cx: int, cy: int,
                         r_out: float, r_in: float, fg, accent):
        """Default fallback concentric profile."""
        draw.ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], outline=fg, width=3)
        if r_in > 0:
            draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=fg, width=3)
        mid_r = (r_out + r_in) / 2.0
        draw.ellipse([cx - mid_r, cy - mid_r, cx + mid_r, cy + mid_r], outline=accent, width=1)
