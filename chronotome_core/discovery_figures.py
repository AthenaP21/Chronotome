"""Research discovery figures shared by guided reports and the batch workflow."""

from functools import lru_cache
from textwrap import shorten
from unicodedata import east_asian_width
from xml.etree import ElementTree as ET

from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import ImageFont


_PALETTE = ("#287583", "#5964a3", "#ac633a", "#826289", "#4b8061", "#94556a", "#426289", "#937632")


def burst_timeline(result):
    bursts, years = result["bursts"], result["years"]
    if bursts.empty:
        return None
    labels = bursts["Term"].unique()[:20]
    fig = Figure(figsize=(12, 1.65 + 0.39 * len(labels)), layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor("#fafafa")
    for year in years.loc[years["Incomplete"], "Year"]:
        ax.axvspan(year - .5, year + .5, color="#f4e3b2")
    ax.set_yticks(range(len(labels)), [s if len(s) <= 38 else s[:37] + "…" for s in labels])
    for label in ax.get_yticklabels():
        label.set_parse_math(False)
    for i, name in enumerate(labels):
        ax.hlines(i, years["Year"].min() - .5, years["Year"].max() + .5, color="#dde6e7", lw=1.2)
        for _, row in bursts.loc[bursts["Term"] == name].iterrows():
            # Do not draw a burst bar across a missing or excluded year.
            active = years.loc[years["Included"] & years["Year"].between(
                row["Burst start"], row["Last observed year"]), "Year"]
            color = "#006c69" if row["Burst end"] == "Ongoing" else "#36588a"
            ax.barh([i] * len(active), 1, left=active - .5, height=.54, color=color, zorder=3)
    ax.set_xlim(years["Year"].min() - .5, years["Year"].max() + .5)
    ax.set_ylim(len(labels) - .45, -.55)
    if len(years) < 14:
        ax.set_xticks(years["Year"])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.set_title("Research bursts by publication year", loc="left", fontweight="bold", pad=14)
    items = [Patch(color="#36588a", label="Ended"), Patch(color="#006c69", label="Ongoing")]
    if years["Incomplete"].any():
        items.append(Patch(color="#f4e3b2", label="Incomplete year"))
    ax.legend(handles=items, loc="lower right", bbox_to_anchor=(1, 1.01), ncol=3,
              borderaxespad=0, frameon=False)
    return fig


def category_shares(report):
    """Illustrate the 15 largest categories without truncating the exported tables."""
    tables = report["tables"]
    top = tables["categories"].head(15).iloc[::-1]
    fig = Figure(figsize=(10.5, 1.65 + .38 * len(top)), facecolor="white", layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor("white")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.grid(axis="x", color="#E3E7EA", linewidth=.7)
    ax.tick_params(length=0, pad=6, colors="#243752")
    bars = ax.barh(range(len(top)), top["Share (%)"], height=.63, color="#254C79")
    ax.set_yticks(range(len(top)), [shorten(text, 46, placeholder="…") for text in top["Category"]],
                  fontsize=10, parse_math=False)
    ax.set_title(report["metadata"]["classification"], loc="left", fontsize=15,
                 weight="bold", color="#15223C", pad=15)
    ax.set_xlabel("Share of classified publications · fractional counting", labelpad=12, color="#243752")
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlim(0, top["Share (%)"].max() * 1.18)
    ax.bar_label(bars, fmt="%.2f%%", color="#254C79", padding=5, fontsize=9)
    return fig


def _theme_lines(labels, width):
    """Keep terms together where possible and split long tokens only as a last resort."""
    font = ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans", weight="bold")), 12)

    @lru_cache(maxsize=1024)
    def advance(char):
        # Browsers may fall back to a full-width glyph for CJK text.
        return 12 if east_asian_width(char) in ("W", "F") else font.getlength(char)

    def measure(text):
        return sum(map(advance, text))

    for label in labels:
        lines = []
        for term in label.split(" · "):
            if lines and measure(lines[-1] + " · " + term) <= width:
                lines[-1] += " · " + term
                continue
            line = ""
            for word in term.split():
                candidate = f"{line} {word}" if line else word
                if measure(candidate) <= width:
                    line = candidate
                    continue
                if line:
                    lines.append(line)
                line, used = "", 0
                for char in word:
                    if used + advance(char) > width:
                        lines.append(line)
                        line, used = "", 0
                    line += char
                    used += advance(char)
            if line:
                lines.append(line)
        yield lines


def _alluvial_svg(result):
    """Ribbon widths count distinct shared terms, not publications switching periods."""
    periods = result["periods"].to_dict("records")
    themes = result["themes"].set_index("Theme").to_dict("index")
    edges = result["transitions"].to_dict("records")
    node_width, pitch, line_height = 220, 360, 16
    labels = (node["Label"] for node in themes.values())
    lines = dict(zip(themes, _theme_lines(labels, node_width - 32)))
    unit = min(18, 360 / max(p["Linked terms"] for p in periods))
    colors, locations, groups = {}, {}, []
    parents = {e["To"]: e["From"] for e in edges if e["Primary"]}
    for e in edges:
        parents.setdefault(e["To"], e["From"])
    for p in periods:
        group = [k for k, v in themes.items() if v["Period"] == p["Period"]]
        group.sort(key=lambda k: locations.get(parents.get(k), (0, float("inf")))[1])
        heights = [max(30 + line_height * len(lines[k]), unit * themes[k]["Terms"]) for k in group]
        y = 0
        for k, h in zip(group, heights):
            colors.setdefault(themes[k]["Lineage"], _PALETTE[len(colors) % len(_PALETTE)])
            locations[k] = (18 + pitch * len(groups), y, h)
            y += h + 14
        groups.append((group, y))
    height = max(220, max(y for _, y in groups))
    width = 36 + node_width + pitch * (len(groups) - 1)
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 {width} {height + 90}",
                      width=str(width), height=str(height + 90), fill="#263238",
                      attrib={"font-family": "Arial, sans-serif", "font-size": "12"})

    def rect(x, y, w, h, color):
        ET.SubElement(root, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=color, rx="4")

    def text(x, y, label, size="12", weight="normal"):
        ET.SubElement(root, "text", x=str(x), y=str(y), attrib={
            "font-size": size, "font-weight": weight, "text-anchor": "middle",
        }).text = label

    rect(0, 0, width, height + 90, "#ffffff")
    for j, ((group, total), p) in enumerate(zip(groups, periods)):
        middle = 18 + node_width / 2 + pitch * j
        dates = str(p["Start"]) if p["Start"] == p["End"] else f"{p['Start']}–{p['End']}"
        text(middle, 25, dates, "16", "bold")
        text(middle, 45, f"{p['Papers']:,} papers · {p['Themes']} themes")
        if not group:
            text(middle, 80, "No linked terms")
        for name in group:
            x, y, h = locations[name]
            y += 68 + (height - total) / 2
            locations[name] = (x, y, h)
            node = themes[name]
            rect(x, y, node_width, h, colors[node["Lineage"]])
            rect(x + 6, y, node_width - 12, h, "#f1f5f6")
            baseline = y + h / 2 + 4 - len(lines[name]) * line_height / 2
            label = ET.SubElement(root, "text", attrib={
                "font-weight": "bold", "text-anchor": "middle", "aria-label": node["Label"],
            })
            for line in lines[name]:
                ET.SubElement(label, "tspan", x=str(middle), y=str(baseline)).text = line
                baseline += line_height
            text(middle, baseline, f"{name} · {node['Terms']} terms", "11")
    # Left/right stacks are independent. Distinct community membership makes
    # the summed ribbon width on either side no larger than the node.
    left = {k: y + (h - unit * themes[k]["Terms"]) / 2 for k, (_, y, h) in locations.items()}
    right = left.copy()
    edges.sort(key=lambda e: (locations[e["From"]][:2], locations[e["To"]][1]))
    for edge in edges:
        a, b = edge["From"], edge["To"]
        x, y, u, v = locations[a][0] + node_width, right[a], locations[b][0], left[b]
        h = unit * edge["Shared terms"]
        right[a] += h
        left[b] += h
        center = (x + u) / 2
        ribbon = (f"M{x} {y} C{center} {y} {center} {v} {u} {v} L{u} {v+h} "
                  f"C{center} {v+h} {center} {y+h} {x} {y+h}Z")
        label = (f"{a} → {b} · {edge['Relationship']} · "
                 f"{edge['Shared terms']} shared terms · similarity {edge['Similarity']:.3f}")
        path = ET.SubElement(root, "path", d=ribbon, fill=colors[themes[a]["Lineage"]], role="button",
                             tabindex="0", opacity=".55" if edge["Primary"] else ".30",
                             attrib={"aria-label": label, "data-transition": edge["Transition"]})
        ET.SubElement(path, "title").text = label
    return ET.tostring(root, encoding="utf-8")
