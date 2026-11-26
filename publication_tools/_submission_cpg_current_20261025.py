"""Draw the exact current 12-neuron intrinsic topology, without importing model code."""
from __future__ import annotations

import ast
from pathlib import Path
from math import hypot

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "_article1_uniform_20261021_source" / "20261020_195049_b6e22e42d245" / "02_code" / "experiment"


def literal_assignment(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def literal_mask(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fun = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "rybak2002_mask")
    ret = next(n for n in fun.body if isinstance(n, ast.Return))
    return ast.literal_eval(ret.value.args[0])


names = literal_assignment(SRC / "network_config.py", "NEURON_NAMES")
weights = literal_assignment(SRC / "network_config.py", "BASELINE_WEIGHTS")
mask = literal_mask(SRC / "rybak2002_data.py")
assert len(names) == 12 and len(weights) == 26
edges = []
for connection, magnitude in weights.items():
    src, dst = connection.split("->")
    sign = mask[names.index(dst)][names.index(src)]
    assert sign in (-1, 1), connection
    edges.append((src, dst, sign * magnitude))
assert sum(v != 0 for row in mask for v in row) == len(edges)

tnr = font_manager.findfont("Times New Roman", fallback_to_default=False)
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 9,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "stix", "axes.unicode_minus": False,
})

fig, ax = plt.subplots(figsize=(6.70, 5.85))
fig.subplots_adjust(left=0.025, right=0.975, top=0.985, bottom=0.025)
ax.set(xlim=(-0.16, 10.16), ylim=(-0.25, 8.0))
ax.axis("off")
blue, red, gray = "#126188", "#AB3434", "#5D656D"
pos = {
    "CPG_IN_Flex": (1.35, 5.85), "CPG_N_Flex": (3.50, 5.85),
    "Ib_IN_Flex": (1.35, 3.80), "Ia_IN_Flex": (3.50, 3.80),
    "MN_Flex": (1.95, 1.70), "R_Flex": (3.70, 1.70),
    "CPG_IN_Ext": (8.65, 5.85), "CPG_N_Ext": (6.50, 5.85),
    "Ib_IN_Ext": (8.65, 3.80), "Ia_IN_Ext": (6.50, 3.80),
    "MN_Ext": (8.05, 1.70), "R_Ext": (6.30, 1.70),
}
for x, title in ((0.40, "Flexor half-centre"), (5.20, "Extensor half-centre")):
    ax.add_patch(FancyBboxPatch((x, 1.03), 4.40, 6.30,
        boxstyle="round,pad=0.02,rounding_size=0.13", lw=0.8,
        edgecolor="#A2A9AE", facecolor="#FAFAFA", zorder=0))
    ax.text(x + 2.20, 7.04, title, ha="center", va="center", fontsize=11.2)

# Paths are curved to keep homologous reciprocal connections distinguishable.
curves = {
    "Ia_IN_Ext->CPG_IN_Flex": -0.19,
    "Ia_IN_Flex->CPG_IN_Ext": 0.19,
    "CPG_N_Ext->CPG_N_Flex": 0.15,
    "CPG_N_Flex->CPG_N_Ext": 0.15,
    "Ib_IN_Ext->Ib_IN_Flex": -0.28,
    "Ib_IN_Flex->Ib_IN_Ext": -0.28,
    "Ia_IN_Ext->Ia_IN_Flex": 0.17,
    "Ia_IN_Flex->Ia_IN_Ext": 0.17,
    "CPG_N_Flex->Ia_IN_Flex": 0.00,
    "CPG_N_Ext->Ia_IN_Ext": 0.00,
    "CPG_N_Flex->MN_Flex": -0.20,
    "CPG_N_Ext->MN_Ext": 0.20,
    "Ia_IN_Ext->MN_Flex": 0.08,
    "Ia_IN_Flex->MN_Ext": -0.08,
    "R_Flex->Ia_IN_Flex": -0.26,
    "R_Ext->Ia_IN_Ext": 0.26,
    "R_Flex->MN_Flex": 0.25,
    "MN_Flex->R_Flex": 0.25,
    "R_Ext->MN_Ext": 0.25,
    "MN_Ext->R_Ext": 0.25,
    "R_Ext->R_Flex": 0.16,
    "R_Flex->R_Ext": 0.16,
}


def arrow(src, dst, sign, rad=0, color=None, lw=1.03, shrink=18.0, dashed=False, zorder=2):
    color = color or (blue if sign > 0 else red)
    # Shrink to the actual rectangular boundary along each curved endpoint
    # tangent; a fixed shrink would hide horizontal inhibitory terminals.
    p0 = ax.transData.transform(src)
    p1 = ax.transData.transform(dst)
    control = ((p0[0] + p1[0]) / 2 + rad * (p1[1] - p0[1]),
               (p0[1] + p1[1]) / 2 - rad * (p1[0] - p0[0]))
    def endpoint_shrink(point, tangent, fallback):
        if point not in pos.values():
            return fallback
        centre = ax.transData.transform(point)
        corner = ax.transData.transform((point[0] + 0.61, point[1] + 0.27))
        hw, hh = abs(corner[0] - centre[0]), abs(corner[1] - centre[1])
        dx, dy = tangent
        ratio = min(hw / abs(dx) if abs(dx) > 1e-9 else float("inf"),
                    hh / abs(dy) if abs(dy) > 1e-9 else float("inf"))
        return ratio * hypot(dx, dy) * 72 / fig.dpi + 1.2
    sa = endpoint_shrink(src, (control[0] - p0[0], control[1] - p0[1]), shrink)
    sb = endpoint_shrink(dst, (p1[0] - control[0], p1[1] - control[1]), shrink)
    patch = FancyArrowPatch(src, dst,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=("-|>" if sign > 0 else "-[,widthB=0.40,lengthB=0"),
        mutation_scale=10.5, shrinkA=sa, shrinkB=sb,
        linewidth=lw, color=color, linestyle=("--" if dashed else "-"), zorder=zorder)
    patch.set_path_effects([patheffects.Stroke(linewidth=lw + 1.7, foreground="white"), patheffects.Normal()])
    ax.add_patch(patch)
    return patch


for src, dst, weight in edges:
    connection = src + "->" + dst
    arrow(pos[src], pos[dst], weight, rad=curves.get(connection, 0.0))

# All neurons use a common neutral shape; terminal symbols encode connection sign.
for name, (x, y) in pos.items():
    label = name.replace("_Flex", "").replace("_Ext", "").replace("_", "-")
    if label == "R":
        label = "R-IN"
    ax.add_patch(FancyBboxPatch((x - 0.59, y - 0.255), 1.18, 0.51,
        boxstyle="round,pad=0.015,rounding_size=0.10", lw=0.9,
        edgecolor="#363B40", facecolor="white", zorder=6))
    ax.text(x, y, label, ha="center", va="center", fontsize=9.6, zorder=7)

# One shared drive within each half-centre is routed to both CPG neurons.
for left, jf in ((True, r"$J_F$"), (False, r"$J_E$")):
    suffix = "Flex" if left else "Ext"
    x = 2.425 if left else 7.575
    ax.text(x, 6.63, jf, ha="center", va="center", fontsize=12.2, color="#222222")
    for target in ("CPG_IN_" + suffix, "CPG_N_" + suffix):
        arrow((x, 6.50), pos[target], 1, color=gray, shrink=10, lw=0.95, zorder=5)

# Numeric labels refer to magnitudes; negative terminal symbols remain explicit.
labels = [
    (5.0, 6.17, "0.6"), (5.0, 5.53, "0.8"),
    (5.0, 4.83, "0.3"), (5.0, 2.78, "0.3"),
    (5.0, 4.11, "0.4"), (5.0, 3.49, "0.4"),
]
for x, y, label in labels:
    ax.text(x, y, label, ha="center", va="center", fontsize=8.9, color=red,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7}, zorder=9)

for suffix, mx, label in (("Flex", 1.95, "Flexor muscle"), ("Ext", 8.05, "Extensor muscle")):
    ax.add_patch(FancyBboxPatch((mx - 0.88, 0.26), 1.76, 0.48,
        boxstyle="round,pad=0.015,rounding_size=0.08", lw=0.8,
        edgecolor="#4B555D", facecolor="#EDF3F6", zorder=5))
    ax.text(mx, 0.50, label, ha="center", va="center", fontsize=9.0, zorder=6)
    arrow(pos["MN_" + suffix], (mx, 0.75), 1, color=gray, shrink=6.0, lw=1.0, zorder=5)

# Abstract sensory loop, not a quantitative projection diagram.
for suffix, x, tx, label_rot in (("Flex", 0.12, -0.04, 90), ("Ext", 9.88, 10.04, 270)):
    mx = pos["MN_" + suffix][0]
    ax.plot([mx - (0.88 if suffix == "Flex" else -0.88), x, x],
            [0.50, 0.50, 5.05], color=gray, ls=(0, (3, 2)), lw=0.9, zorder=1)
    arrow((x, 5.05), (0.43 if suffix == "Flex" else 9.57, 5.05),
          1, color=gray, shrink=0, lw=0.9, dashed=True, zorder=1)
    ax.text(tx, 2.68, "Afferent input", rotation=label_rot, ha="center", va="center", fontsize=8.7, color=gray)

# Compact, unambiguous sign legend below the drawing.
arrow((0.7, -0.08), (1.42, -0.08), 1, color=blue, shrink=0, lw=1.05, zorder=8)
ax.text(1.57, -0.08, "Excitatory", va="center", fontsize=8.8)
arrow((3.20, -0.08), (3.92, -0.08), -1, color=red, shrink=0, lw=1.05, zorder=8)
ax.text(4.07, -0.08, "Inhibitory", va="center", fontsize=8.8)
ax.text(6.0, -0.08, "Unlabelled intrinsic magnitudes: 0.5", va="center", fontsize=8.8)

pdf = ROOT / "_submission_cpg_current_20261025.pdf"
png = ROOT / "_submission_cpg_current_20261025.png"
fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
fig.savefig(png, dpi=400, bbox_inches="tight", pad_inches=0.04)
plt.close(fig)
print(f"Validated {len(names)} neurons and {len(edges)} signed intrinsic edges; Times New Roman: {tnr}")
print(pdf)
print(png)
