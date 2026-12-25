"""Join template, simulator and results into one self-contained page. Run: python web/build.py"""
import json
from pathlib import Path

W = Path(__file__).resolve().parent
read = lambda p: json.loads((W.parent / p).read_text())
keep = lambda rows, ks: [{k: r[k] for k in ks} for r in rows]

P = read("params.json")
labels = {"base": "Baseline (half the day in sun)", "no sun": "Always shaded", "full sun": "Always in the sun",
          "pack price -40 %": "Pack 40% cheaper", "ageing x0.7": "Cells age 30% less", "resistance x1.5": "Cell resistance 50% higher",
          "cell-to-case x2": "Cell-to-case path 2x better"}
sens = {s["case"]: s for s in read("results/sensitivity.json")}
grid = [r for r in read("results/grid.json") if r["cooling"] == "stock" and r["limit"] == 1.0]
data = {"P": P, "optimum": keep(read("results/optimum.json"), ["city", "rider", "kind", "total", "soc_max", "delay_h", "hw", "t_set"]),
        "grid": keep(grid, ["city", "rider", "total"]),
        "sens": [{"label": v, "liquid": sens[k]["liquid"]} for k, v in labels.items()],
        "unc": read("results/uncertainty.json"), "brk": read("results/breakeven.json"),
        # only a measured log may appear on the page; the made-up demo writes to a different file
        "valid": read("results/validation.json") if (W.parent / "results/validation.json").exists() else None}
page = (W / "template.html").read_text()
for k, v in {"DATA": json.dumps(data, ensure_ascii=False), "ENGINE": (W / "twin.js").read_text(),
             "HOT": (W / "restore.html").read_text()}.items():
    page = page.replace(f"@@{k}@@", v)
assert "@@" not in page
(W / "index.html").write_text(page)
