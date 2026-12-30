"""Build the public viewer with a single shared, cacheable signal file."""
import argparse
import hashlib
import json
from pathlib import Path

from build_upload import render_upload, link_upload
from audit import FILES, MODELS, read_predictions
from build_viewer import CLASSES, FS, HERE, ROOT, read_record


def render(name, other, asset):
    folder = HERE if name == "viewer" else ROOT / "s_preserving"
    html = (folder / f"{name}.template.html").read_text(encoding="utf8")
    css = (HERE / "viewer.css").read_text(encoding="utf8")
    if folder != HERE:
        css += (folder / "comparison.css").read_text(encoding="utf8")
    js = "\n".join(p.read_text(encoding="utf8") for p in [HERE / "signal.js", folder / f"{name}.js"])
    html = html.replace("/* VIEWER_STYLES */", css).replace("/* VIEWER_APP */", js)
    html = html.replace("Model file fingerprints", "Prediction file fingerprints")
    html = html.replace("</footer>", other + "</footer>")
    return html.replace('<script id="data" type="application/json">/* VIEWER_DATA */</script>',
                        f'<script src="{asset}"></script>')


def build(raw, out):
    frame = read_predictions()
    records = {}
    for rid, rows in frame.groupby("record"):
        record, *_ = read_record(raw, rid, rows.reference)
        record["pred"] = {key: "".join(rows[key]) for key in MODELS}
        records[rid] = record
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in FILES}
    payload = dict(fs=FS, classes=CLASSES, records=records, modelIds=ids)
    data = "window.ecgData=" + json.dumps(payload, separators=(",", ":")) + ";"
    asset = "signals-" + hashlib.sha256(data.encode()).hexdigest()[:12] + ".js"
    out.mkdir(parents=True, exist_ok=True)
    (out / asset).write_text(data, encoding="utf8")
    (out / "analyze.html").write_text(render_upload(), encoding="utf8")
    (out / "pulse.html").write_bytes((HERE / "pulse.html").read_bytes())
    for page, name, link in [
        ("index.html", "comparison", '<a href="./explorer.html">Open ECG Explorer ↗</a>'),
        ("explorer.html", "viewer", '<a href="./">Compare all nine models ↗</a>'),
    ]:
        (out / page).write_text(link_upload(render(name, link, asset)), encoding="utf8")
    print(f"Verified {len(records)} records and {len(frame):,} beats. Built {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.raw, args.out)
