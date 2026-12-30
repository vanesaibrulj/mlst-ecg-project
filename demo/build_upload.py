"""Package the educational uploader without external requests."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent

def render_upload():
    html = (HERE / 'analyze.template.html').read_text(encoding='utf8')
    for tag, name in [('DETECTOR','detect.js'),('FOREST','forest.json'),('SAMPLE','sample.csv')]:
        value = (HERE / name).read_text(encoding='utf8')
        html = html.replace('/* '+tag+' */',json.dumps(value) if tag=='SAMPLE' else value)
    return html

def link_upload(html):
    link = '<div style="text-align:center;padding:12px;background:#181335"><a style="display:inline-block;color:#171233;background:linear-gradient(110deg,#c6adff,#91dcff);padding:9px 22px;border-radius:24px;font:600 15px system-ui;text-decoration:none" href="./analyze.html">＋ Analyze New ECG ↗</a></div>'
    return html.replace('</header>','</header>'+link,1)

if __name__ == '__main__':
    import sys
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    (out/'analyze.html').write_text(render_upload(),encoding='utf8')
