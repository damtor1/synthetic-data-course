"""Generate the 3-page HTML/PDF technical report from saved experiment logs.

Reads:
    - `runs/*/results.json`
    - `runs/*/test-results.json`
    - `pools/*/manifest.jsonl`
    - `evidence/m3_comparison.png`
    - `evidence/final_comparison.png`

Run:
    uv run python scripts/build_report.py --out-html report.html
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from synthdata.config import EVIDENCE_DIR, POOLS_DIR, REPO, RUNS_DIR


def load_run(name: str, split: str) -> dict:
    filename = "results.json" if split == "val" else "test-results.json"
    return json.loads((RUNS_DIR / name / filename).read_text(encoding="utf-8"))


def vals_for(name: str, split: str, metric: str) -> np.ndarray:
    seeds = sorted(load_run(name, split)["seeds"], key=lambda s: s["seed"])
    return np.array([float(s[metric]) for s in seeds], dtype=float)


def fmt_msd(arr: np.ndarray) -> str:
    return f"{arr.mean():.3f} ± {arr.std(ddof=1):.3f}"


def fmt_delta_wtl(arr: np.ndarray, base: np.ndarray) -> str:
    d = arr - base
    w = int(np.sum(d > 1e-9))
    t = int(np.sum(np.abs(d) <= 1e-9))
    lo = int(np.sum(d < -1e-9))
    return f"{d.mean():+.3f} ({w}/{t}/{lo})"


def pool_stats(name: str) -> tuple[int, int, float, float]:
    path = POOLS_DIR / name / "manifest.jsonl"
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            latest[rec["sample_id"]] = rec
    recs = list(latest.values())
    total = len(recs)
    blocked = sum(1 for r in recs if r.get("status") == "safety_blocked")
    mins = sum(float(r.get("seconds", 0.0)) for r in recs) / 60.0
    vram_gb = max(int(r.get("peak_vram_mb", 0)) for r in recs) / 1024.0
    return blocked, total, mins, vram_gb


def img_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_html() -> str:
    m1_rows = [
        ("m1-real", "Imbalanced real data (15 Egyptian Mau)"),
        ("m1-oversample", "Uniform repetition (+55 copies, chosen)"),
        ("m1-augment", "Stronger affine + hue jitter (ablation v1)"),
        ("m1-augment-v2", "Milder rotation + jitter (chosen after ablation)"),
    ]
    t1_html = []
    for run, desc in m1_rows:
        vr = fmt_msd(vals_for(run, "val", "egyptian_mau_recall"))
        vf = fmt_msd(vals_for(run, "val", "macro_f1"))
        tr = fmt_msd(vals_for(run, "test", "egyptian_mau_recall"))
        tf = fmt_msd(vals_for(run, "test", "macro_f1"))
        t1_html.append(
            f"<tr><td><code>{run}</code></td><td>{desc}</td>"
            f"<td class='num'>{vr}</td><td class='num'>{vf}</td>"
            f"<td class='num'>{tr}</td><td class='num'>{tf}</td></tr>"
        )

    def blk_pct(names: list[str]) -> str:
        pcts = []
        for n in names:
            b, tot, _, _ = pool_stats(n)
            pcts.append(100.0 * b / tot)
        if min(pcts) == max(pcts):
            return f"{min(pcts):.1f}%"
        return f"{min(pcts):.1f}–{max(pcts):.1f}%"

    over_tr = vals_for("m1-oversample", "test", "egyptian_mau_recall")
    over_tf = vals_for("m1-oversample", "test", "macro_f1")

    t3_specs = [
        ("m1-real", "(imbalanced)", "None (real data)", False),
        ("m1-oversample", "(+55)", "None (0 min)", False),
        ("m1-augment-v2", "(aug)", "CPU only (0 min)", False),
        ("m2-base", "(T2I, SD 1.5)", None, True),
        ("m3-img2img-str0.9", "", None, False),
        ("m3-ip-scale0.3", "", None, False),
        ("m4-backgrounds", "", None, False),
        ("m4-outpaint-1.25", "", None, False),
    ]
    t3_html = []
    for run, suffix, cost_override, bold in t3_specs:
        vr = f"{vals_for(run, 'val', 'egyptian_mau_recall').mean():.3f}"
        tr_arr = vals_for(run, "test", "egyptian_mau_recall")
        tf_arr = vals_for(run, "test", "macro_f1")
        tr = fmt_msd(tr_arr)
        tf = fmt_msd(tf_arr)
        if run == "m1-oversample":
            d_rec = "Baseline"
            d_f1 = "Baseline"
        else:
            d_rec = fmt_delta_wtl(tr_arr, over_tr)
            d_f1 = fmt_delta_wtl(tf_arr, over_tf)
        if cost_override is not None:
            cost = cost_override
        else:
            b, tot, mins, _ = pool_stats(run)
            gpu_tag = "T4" if run == "m2-base" else "L4"
            vram_str = "4.4 GB" if "ip-" in run else "3.2 GB"
            cost = f"~3m ref ({mins:.1f}m {gpu_tag}) / {vram_str} / {100.0 * b / tot:.1f}%"
        row_cls = " class='highlight'" if bold else ""
        lbl = f"<code>{run}</code> {suffix}".strip()
        if bold:
            t3_html.append(
                f"<tr{row_cls}><td>{lbl}</td><td class='num'><b>{vr}</b></td>"
                f"<td class='num'><b>{tr}</b></td><td class='num'><b>{d_rec}</b></td>"
                f"<td class='num'><b>{tf}</b></td><td class='num'><b>{d_f1}</b></td>"
                f"<td>{cost}</td></tr>"
            )
        else:
            t3_html.append(
                f"<tr{row_cls}><td>{lbl}</td><td class='num'>{vr}</td>"
                f"<td class='num'>{tr}</td><td class='num'>{d_rec}</td>"
                f"<td class='num'>{tf}</td><td class='num'>{d_f1}</td>"
                f"<td>{cost}</td></tr>"
            )

    fig1_uri = img_data_uri(EVIDENCE_DIR / "m3_comparison.png")
    fig2_uri = img_data_uri(EVIDENCE_DIR / "final_comparison.png")

    m2_sdxl_same_rec = fmt_msd(vals_for("m2-sdxl-turbo-same-prompt", "val", "egyptian_mau_recall"))
    m2_sdxl_same_f1 = fmt_msd(vals_for("m2-sdxl-turbo-same-prompt", "val", "macro_f1"))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Synthetic Data Generation with Diffusion Models — Technical Report</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 11mm 12mm 11mm 12mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, Helvetica, sans-serif;
    font-size: 8.65pt;
    line-height: 1.34;
    color: #1c2430;
    margin: 0;
  }}
  .page {{
    page-break-after: always;
  }}
  .page:last-child {{
    page-break-after: auto;
  }}
  .kicker {{
    font-size: 7.4pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #2c5282;
    text-transform: uppercase;
    margin-bottom: 2px;
  }}
  h1 {{
    font-size: 15.8pt;
    line-height: 1.15;
    color: #0f294a;
    margin: 0 0 3px 0;
  }}
  .subtitle {{
    font-size: 8.9pt;
    color: #4a5568;
    margin-bottom: 3px;
  }}
  .meta {{
    font-size: 7.6pt;
    color: #4a5568;
    border-bottom: 1.4px solid #cbd5e1;
    padding-bottom: 5px;
    margin-bottom: 7px;
  }}
  .abstract {{
    background: #f1f5f9;
    border-left: 3px solid #2b6cb0;
    padding: 6px 9px;
    margin-bottom: 8px;
    font-size: 8.4pt;
  }}
  .abstract-title {{
    font-size: 7.5pt;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #1e40af;
    margin-bottom: 2px;
  }}
  h2 {{
    font-size: 10.3pt;
    color: #0f294a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 2px;
    margin: 8px 0 4px 0;
  }}
  ul, ol {{
    margin: 3px 0 5px 16px;
    padding: 0;
  }}
  li {{
    margin-bottom: 2.5px;
  }}
  p {{
    margin: 3px 0 5px 0;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.9pt;
    background: #f1f5f9;
    padding: 0 2.5px;
    border-radius: 2px;
    color: #0f172a;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4px 0 6px 0;
    font-size: 7.75pt;
  }}
  th {{
    background: #1a365d;
    color: #ffffff;
    text-align: left;
    padding: 3.5px 5px;
    font-weight: 600;
  }}
  td {{
    padding: 3px 5px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  tr.highlight td {{
    background: #eff6ff;
  }}
  th.num, td.num {{
    text-align: right;
    white-space: nowrap;
  }}
  .caption {{
    font-size: 7.6pt;
    color: #334155;
    margin: 2px 0 6px 0;
  }}
  .fig {{
    text-align: center;
    margin: 2px 0 3px 0;
  }}
  .fig img {{
    width: 96%;
    max-height: 82mm;
    object-fit: contain;
  }}
  .fig-wide img {{
    width: 98%;
    max-height: 76mm;
    object-fit: contain;
  }}
  .rec-box {{
    background: #f0fdf4;
    border: 1px solid #86efac;
    border-left: 3.5px solid #15803d;
    padding: 6px 9px;
    margin: 5px 0;
    font-size: 8.2pt;
  }}
  .badge {{
    display: inline-block;
    font-size: 7.1pt;
    font-weight: 700;
    color: #ffffff;
    padding: 1px 5px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: middle;
  }}
  .b-use {{ background: #15803d; }}
  .b-rev {{ background: #b45309; }}
  .b-rej {{ background: #b91c1c; }}
  .foot {{
    font-size: 7.4pt;
    color: #475569;
    margin-top: 5px;
  }}
</style>
</head>
<body>

<div class="page">
  <div class="kicker">Synthetic Data Generation with Diffusion Models • Technical Report</div>
  <h1>Can Diffusion-Generated Images Improve Recognition of an Underrepresented Cat Breed?</h1>
  <div class="subtitle">Controlled Evaluation of Text-to-Image, Photo-Conditioned, and Pixel-Preserving Diffusion Pools on Oxford-IIIT Pet</div>
  <div class="meta">
    <b>Author:</b> Damian Tórz (Album No. 502836) &nbsp;|&nbsp;
    <b>Artifacts:</b> <code>EXPERIMENTS.md</code> · <code>src/synthdata/balance.py</code> · <code>scripts/check_meeting1.py</code> · <code>scripts/make_evidence.py</code> · <code>runs/</code> · <code>pools/</code> · <code>evidence/</code>
  </div>

  <div class="abstract">
    <div class="abstract-title">ABSTRACT</div>
    We test whether adding 55 diffusion-generated training images to a 15-photo minority class (<i>Egyptian Mau</i>) improves breed recognition without harming seven majority cat breeds. Across 22 runs (5 seeds each) spanning classical baselines, text-to-image (T2I), <code>img2img</code>, <code>IP-Adapter</code>, background <code>inpaint</code>, and canvas <code>outpaint</code>, eight models were chosen strictly on validation before held-out evaluation on 240 test photos. Unconditioned SD 1.5 T2I (<code>m2-base</code>) is the only synthetic method that consistently beats classical oversampling beyond 5-seed variance (+5.3 pp test recall, 4/1/0 seeds; +2.2 pp 240-photo Macro-F1, 5/5 seeds), demonstrating that novel poses and scenes away from the 15 training photos matter more than per-image sharpness.
  </div>

  <h2>1. Problem &amp; Fixed Experimental Protocol</h2>
  <ul>
    <li><b>Research question:</b> Can diffusion-generated images improve Egyptian Mau recall without degrading accuracy on the other seven breeds?</li>
    <li><b>Dataset (<code>data/split.csv</code>):</b> Eight Oxford-IIIT Pet cat breeds (70 training photos each, except Egyptian Mau with 15; <b>20 validation</b> photos/breed = 160 total, 1 photo = 5.0 pp; <b>30 test</b> photos/breed = 240 total, 1 photo = 3.33 pp).</li>
    <li><b>Fixed budget &amp; classifier:</b> Every method adds <b>+55 Egyptian Mau examples</b> (total 70) and fine-tunes ImageNet-pretrained <b>EfficientNet-B0</b> for 8 epochs (<code>batch_size=64</code>) across <b>5 seeds (0–4)</b> with shared <code>TRAIN_TRANSFORM</code> (random resized crop, flip, mild colour jitter).</li>
    <li><b>Evaluation &amp; reproducibility discipline:</b> Primary metrics are <b>Egyptian Mau Recall</b> and <b>8-breed Macro-F1</b>. One setting changes at a time, generation accesses only the 15 training photos, failed pools are preserved, test evaluation runs only on validation-selected runs, and differences smaller than 5-seed spread are treated as noise.</li>
  </ul>

  <h2>2. Real-Data Baselines &amp; Verification (Meeting 1)</h2>
  <p>We implemented <code>oversample()</code> and both augmentation variants in <code>src/synthdata/balance.py</code>: <code>augment_v1()</code> (<code>m1-augment</code>: ±15° affine, ±0.05 hue jitter) and <code>augment()</code> v2 (<code>m1-augment-v2</code>: flip, ±8° rotation, mild colour jitter without hue shift). Using <code>scripts/check_meeting1.py</code>, we verified across seeds 0–4 and all saved <code>runs/m1-oversample/seed-*/run.json</code> logs that <code>oversample()</code> adds exactly <b>55</b> entries (<b>70</b> total Egyptian Mau copies: 10 photos repeated 4× and 5 repeated 3×), and saved a 4×5 visual grid (<code>evidence/m1_augment_grid.png</code>) confirming both <code>augment_v1</code> and <code>augment</code> keep the spotted coat recognisable. Restoring class balance (<code>m1-oversample</code>) gives the clear above-noise gain (+19.0 pp val / +18.0 pp test recall over <code>m1-real</code>); differences among <code>m1-oversample</code>, <code>m1-augment</code>, and <code>m1-augment-v2</code> are all <b>within 5-seed noise</b>.</p>

  <div class="caption"><b>Table 1.</b> Meeting 1 real-data baselines (5 seeds, Mean ± SD).</div>
  <table>
    <thead>
      <tr><th>Run</th><th>Configuration</th><th class="num">Val Recall</th><th class="num">Val Macro-F1</th><th class="num">Test Recall</th><th class="num">Test Macro-F1</th></tr>
    </thead>
    <tbody>
      {"".join(t1_html)}
    </tbody>
  </table>

  <h2>3. Generative Methods &amp; Visual Failure Audit (Meetings 2–4)</h2>
  <p>Each diffusion pool generated 110 candidate 512×512 images (<code>seed=1000..1109</code>), from which 55 usable (non-<code>safety_blocked</code>) images were sampled per training seed:</p>
  <ul>
    <li><b>Meeting 2 (T2I):</b> <code>m2-base</code> (<code>sd15</code>, <code>steps=30</code>, <code>guidance=7.5</code>, 2 alternating prompts) reached <b>0.840 ± 0.042</b> val recall and <b>0.910 ± 0.022</b> Macro-F1. Doubling guidance (<code>m2-guidance15</code>, 0.800 ± 0.061) stayed within seed spread; cutting steps to 10 (<code>m2-steps10</code>, 0.840 ± 0.042) matched <code>m2-base</code> despite fused-body artifacts. Isolating the model change under the <b>identical 2 prompts</b>, <code>m2-sdxl-turbo-same-prompt</code> (<code>sdxl-turbo</code>, 4 steps, <code>guidance=0.0</code>) dropped val recall by <b>−12.0 pp</b> (&gt; 3 SDs) to <b>{m2_sdxl_same_rec}</b> ({m2_sdxl_same_f1} Macro-F1) due to repetitive studio templates; the earlier confounded single close-up prompt pool (<code>m2-sdxl-turbo</code>) dropped another −5.0 pp to 0.670 ± 0.057. Chosen: <code>m2-base</code>.</li>
    <li><b>Meeting 3 (Photo-conditioned):</b> Holding <code>m2-base</code> prompts/settings fixed, <code>img2img</code> (<code>strength</code> 0.3→0.9) raised val recall by <b>+11.0 pp</b> over the full sweep (0.730 ± 0.057 → 0.840 ± 0.065, exceeding seed spread), while intermediate steps (0.5 vs. 0.7) overlapped. Across <code>IP-Adapter</code> scales (0.3→1.0), metrics remained <b>flat within seed noise</b> (0.770 ± 0.084 → 0.730 ± 0.045 recall; 0.907 → 0.899 Macro-F1), even though visual rigidity, colour casts, and safety blocks worsened at <code>scale=1.0</code> (Fig. 1). Chosen: <code>m3-img2img-str0.9</code> and <code>m3-ip-scale0.3</code>.</li>
    <li><b>Meeting 4 (Pixel-preserving edits):</b> <code>inpaint</code> preserved real cats via trimaps (14 sources; skipping broken <code>Egyptian_Mau_165</code>); both <code>m4-backgrounds</code> (4 scenes, 0.730 ± 0.057) and <code>m4-background-one</code> (1 scene, 0.720 ± 0.045) stayed <b>within seed spread of <code>m1-oversample</code></b> (0.690 ± 0.042) and trailed <code>m2-base</code> by −11.0 pp. <code>outpaint</code> mild scales (1.25–1.5) overlapped oversampling within noise while <code>2.0</code> dropped clearly below (0.620 ± 0.057). Chosen: <code>m4-backgrounds</code> and <code>m4-outpaint-1.25</code>.</li>
  </ul>
</div>

<div class="page">
  <div class="fig">
    <img src="{fig1_uri}" alt="Meeting 3 validation sweeps" />
  </div>
  <div class="caption"><b>Figure 1.</b> Meeting 3 validation sweeps (5 seeds). Moving far from the 15 training photos in <code>img2img</code> (0.3→0.9, left) yields a +11.0 pp full-range gain, whereas <code>IP-Adapter</code> metrics (0.3→1.0, right) remain flat within seed spread despite worsening visual rigidity and safety blocks at scale 1.0.</div>

  <div class="caption"><b>Table 2.</b> Key visual failure modes audited on contact sheets (<code>#0–#23</code>) and <code>safety_blocked</code> rates (<code>manifest.jsonl</code>, <i>n</i> = 110).</div>
  <table>
    <thead>
      <tr><th>Pool / Regime</th><th>Dominant Failure Mode</th><th>Est. Rate / Blocks</th><th>Effect on Classifier</th></tr>
    </thead>
    <tbody>
      <tr><td><code>m2-sdxl-turbo-same-prompt</code></td><td>Template &amp; lighting uniformity</td><td>High / {blk_pct(["m2-sdxl-turbo-same-prompt"])}</td><td>Clean model-only switch (same 2 prompts): crisp cats, but repetitive studio wall/rug or tight headshots (−12.0 pp val recall vs. <code>m2-base</code>).</td></tr>
      <tr><td><code>m2-sdxl-turbo</code> (confounded)</td><td>Compositional mode collapse</td><td>~100% / {blk_pct(["m2-sdxl-turbo"])}</td><td>Changed both model and 1 close-up prompt; identical tight face crops (−17.0 pp val recall vs. <code>m2-base</code>).</td></tr>
      <tr><td><code>m3-img2img-str0.3–0.5</code></td><td>Verbatim artifact copying</td><td>~100% / {blk_pct(["m3-img2img-str0.3", "m3-img2img-str0.5"])}</td><td>Preserves <code>"© Chanan"</code> / <code>"Helmi"</code> watermarks and wire-mesh cages; acts like jittered oversampling.</td></tr>
      <tr><td><code>m3-ip-scale0.7–1.0</code></td><td>Pose rigidity &amp; colour cast</td><td>High / {blk_pct(["m3-ip-scale0.7", "m3-ip-scale1.0"])}</td><td>Stiff seated poses, Savannah-like elongation, magenta lighting, and 6/110 safety blocks at scale 1.0.</td></tr>
      <tr><td><code>m4-backgrounds / -one</code></td><td>Fur-bleeding &amp; 2nd cat head</td><td>~35–44% / {blk_pct(["m4-backgrounds", "m4-background-one"])}</td><td>Spots bleed onto sofas (~35–44%), extra heads appear (~15%), skips <code>Egyptian_Mau_165</code>; erases watermarks/cages.</td></tr>
      <tr><td><code>m4-outpaint-1.25–2.0</code></td><td>Framed wall prints &amp; tiny cat</td><td>~31–46% / {blk_pct(["m4-outpaint-1.25", "m4-outpaint-1.5", "m4-outpaint-2.0"])}</td><td>Turns studio shots into framed prints; keeps watermarks/cages; shrinks cat to 25–64% of frame area.</td></tr>
    </tbody>
  </table>

  <h2>4. Final Held-Out Test Comparison, Transfer &amp; Costs (Meeting 5)</h2>
  <div class="caption"><b>Table 3.</b> Held-out test results for all 8 chosen runs (240 photos, 5 seeds), paired test Δ and Win/Tie/Loss (W/T/L) vs. <code>m1-oversample</code>, and pool cost (<code>manifest.jsonl</code> / RTX 5070 Ti ref.).</div>
  <table>
    <thead>
      <tr><th>Run (Mode)</th><th class="num">Val Rec</th><th class="num">Test Rec (Mean±SD)</th><th class="num">Δ Rec (W/T/L)</th><th class="num">Test F1 (Mean±SD)</th><th class="num">Δ F1 (W/T/L)</th><th>GPU Cost / VRAM / Blocks</th></tr>
    </thead>
    <tbody>
      {"".join(t3_html)}
    </tbody>
  </table>
</div>

<div class="page">
  <div class="fig-wide">
    <img src="{fig2_uri}" alt="Final test comparison" />
  </div>
  <div class="caption"><b>Figure 2.</b> Held-out test performance across all 8 chosen runs (open circles: seeds 0–4; filled markers: Test Mean ± SD) vs. validation means (hollow diamonds) and baseline reference lines (<code>m1-oversample</code> dashed, <code>m1-augment-v2</code> dotted).</div>

  <p><b>Validation-to-test transfer &amp; uncertainty:</b> Macro ordering held cleanly on test—<b>6 of 8 recall ranks are identical</b>. However, only <b><code>m2-base</code></b> clears the seed-spread bar over classical oversampling on test: it ties <code>m3-img2img-str0.9</code> on test recall (0.747) with half the seed variance (SD 0.030 vs. 0.056) and opens a <b>+1.5 pp Macro-F1 lead</b> (0.900 vs. 0.885; <b>+2.2 pp over <code>m1-oversample</code>, 5/0/0 seeds</b>) by lifting recall on the other seven breeds (<b>0.923</b>, including Bengal 0.920). By contrast, test recall and Macro-F1 differences of <code>m3-img2img-str0.9</code>, <code>m4-backgrounds</code> (2W/3L on F1), and <code>m3-ip-scale0.3</code> relative to <code>m1-oversample</code> all fall <b>within seed spread</b>. With 20 val and 30 test Egyptian Mau photos (1 photo = 5.0 / 3.33 pp), the −9.3 pp val→test drop reflects selection optimism on 20 val photos; on 240-photo Macro-F1 (0.42 pp/photo), <code>m2-base</code>'s separation is tight.</p>

  <h2>5. Five Course Questions (Synthesis)</h2>
  <ol>
    <li><b>Beats baselines on test?</b> Yes, convincingly only for <code>m2-base</code> (+5.3 pp test recall, 4/1/0; +2.2 pp Macro-F1, 5/0/0 vs. <code>m1-oversample</code>; +8.7 pp recall, +2.5 pp F1, 5/0/0 vs. <code>m1-augment-v2</code>). <code>m3-img2img-str0.9</code>, <code>m3-ip-scale0.3</code>, and <code>m4-backgrounds</code> stay within seed spread of <code>m1-oversample</code>, while <code>m4-outpaint-1.25</code> loses on both metrics.</li>
    <li><b>Most important Meeting 2 setting?</b> <b>Model architecture (<code>sd15</code> vs. <code>sdxl-turbo</code>):</b> under identical 2 prompts, switching to <code>m2-sdxl-turbo-same-prompt</code> cut val recall by <b>−12.0 pp</b> (0.840→0.720, &gt; 3 SDs) and Macro-F1 by −1.9 pp due to repetitive 4-step studio templates, whereas doubling guidance (−4.0 pp) stayed within seed noise and cutting steps to 10 (0.0 pp) had no effect. (The confounded single-prompt pool dropped another −5.0 pp.)</li>
    <li><b>How close to real photos?</b> <b>Far, not close:</b> <code>img2img</code> gained +11.0 pp over 0.3→0.9 by erasing watermarks/cages and generating new poses, whereas <code>IP-Adapter</code> metrics stayed flat within noise across 0.3→1.0 while visual rigidity and safety blocks worsened at scale 1.0.</li>
    <li><b>New cats or new backgrounds?</b> <b>New cats:</b> <code>m4-backgrounds</code> stays within seed spread of <code>m1-oversample</code> on val (0.730 vs. 0.690) and test (0.740 vs. 0.693; Macro-F1 0.881 vs. 0.878, 2/0/3), trailing <code>m2-base</code> by 11.0 pp on val recall and 1.9 pp on test Macro-F1.</li>
    <li><b>Cost &amp; failure rates?</b> ~3 min/pool on RTX 5070 Ti (3.2 GB VRAM; 4.4 GB + 3 GB adapter for <code>IP-Adapter</code>; ~2 min / 7.5 GB for <code>sdxl-turbo</code>); 0–0.9% safety blocks on chosen pools (up to 6.4% on mistuned runs), vs. 35–46% visual artifacts in <code>inpaint</code>/<code>outpaint</code>.</li>
  </ol>

  <h2>6. Recommendation &amp; Reproducibility</h2>
  <div class="rec-box">
    <p><b>Result &amp; Uncertainty:</b> <code>m2-base</code> (unconditioned SD 1.5 T2I) delivers the best test recall (<b>0.747 ± 0.030</b>), highest 8-breed Macro-F1 (<b>0.900 ± 0.009</b>), lowest synthetic seed SD, and highest non-target breed recall (<b>0.923</b>). While 30 test photos/breed make small recall gaps noisy, 5/5 seed wins and a +1.5–2.2 pp 240-photo Macro-F1 lead clearly separate <code>m2-base</code>.</p>
    <p><b>Trade-off:</b> Adds ~3 min GPU generation (3.2 GB VRAM) and ~15–20% benign visual flaws, with no adapters, no segmentation masks, and no conditioning on the 15 training photos (eliminating watermark/cage leakage).</p>
    <p><span class="badge b-use">USE</span> <code>m2-base</code> (SD 1.5 T2I, <code>guidance=7.5</code>, multi-prompt) when the base diffusion model already knows the minority concept.</p>
    <p><span class="badge b-rev">REVISE</span> <code>m3-img2img-str0.9</code>, <code>m3-ip-scale0.3</code>, and <code>m4-backgrounds</code>—test gains over <code>m1-oversample</code> do not clear seed noise while adding complexity and lower Macro-F1; revisit only for domains unknown to T2I priors or with filtering.</p>
    <p><span class="badge b-rej">REJECT</span> <code>m4-outpaint-*</code>, low-strength <code>img2img</code> (≤0.5), and <code>sdxl-turbo</code> (both <code>m2-sdxl-turbo-same-prompt</code> and <code>m2-sdxl-turbo</code>), which fail to beat simple oversampling beyond seed noise.</p>
  </div>

  <div class="foot">
    <b>Reproducibility:</b> Verification checks (<code>scripts/check_meeting1.py</code>), tables and plots (<code>scripts/make_evidence.py</code>), and this report (<code>scripts/build_report.py</code>) regenerate deterministically from <code>src/synthdata/balance.py</code>, <code>runs/</code>, <code>pools/</code>, and <code>evidence/</code>.
  </div>
</div>

</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-html", type=Path, default=REPO / "report.html")
    args = parser.parse_args()
    args.out_html.write_text(build_html(), encoding="utf-8")
    print(f"Wrote {args.out_html}")


if __name__ == "__main__":
    main()
