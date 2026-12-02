"""Human-readable plan for a resolved recipe (quick preview).

Ported from geocrawler-datagenerator ``datagenerator/recipe/preview.py``
(Cacey Chen, 37d55cd). Changes on port: no closure-count estimate (geocrawler
had WATM statistics only and printed made-up defaults for other RPMs), no
AVO/fluid ledger (not applied in synthoseis, see the resolver warnings), and
no geometry dry run (``build_plan_geometry`` used geocrawler-only APIs and
counted fluid types, not closures).
"""
from __future__ import annotations

from .resolver import ResolvedPlan
from .runtime_estimate import estimate_runtime


def build_plan(plan: ResolvedPlan) -> str:
    """Return the plan text: resolved settings, warnings and a runtime estimate."""
    cs = plan.config.get("cube_shape")
    rt = estimate_runtime(
        angle_count=len(plan.angle_list) if plan.angle_list else 3,
        cube_shape=tuple(cs) if cs else None,
    )

    lines = [plan.to_text(), ""]
    if rt["wall_time_s_est"] is not None:
        wall_min = rt["wall_time_s_est"] / 60
        lines.append(f"Runtime estimate : {wall_min:.1f} min (+/-{wall_min * 0.3:.1f}, rough linear scaling)")
        if rt["peak_rss_gb_est"]:
            lines.append(f"Peak RSS estimate: ~{rt['peak_rss_gb_est']:.1f} GB")
    elif rt["stale_warning"]:
        lines.append(f"Runtime estimate : unavailable ({rt['stale_warning']})")
    return "\n".join(lines)
