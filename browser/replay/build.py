"""Embed the checked results, font licenses and credited detector output in a single viewer."""
import base64
import html
import json
from pathlib import Path

from browser.social import write_page

ROOT = Path(__file__).resolve().parent
FONTS = ROOT / 'fonts'
IDENTITY = ROOT.parent / 'identity'


def uri(path, mime):
    return 'data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def font_faces():
    faces = []
    for weight in (500, 700, 900):
        link = uri(FONTS / f"Lato-{weight}.woff2", "font/woff2")
        faces.append(
            f"@font-face{{font-family:Lato;src:url('{link}') format('woff2');"
            f"font-display:swap;font-weight:{weight}}}"
        )
    return "\n".join(faces)


def build(destination):
    css = font_faces()
    notes = (FONTS / "Lato-OFL.txt").read_text(encoding="utf-8")
    template = (ROOT / 'page.html').read_text(encoding='utf-8')
    data = json.loads((ROOT / 'traces.json').read_text(encoding='utf-8'))
    template = template.replace('/* fonts */',css).replace('__NOTICES__', html.escape(notes))
    template = template.replace('__TRACE__',json.dumps(data).replace('<',r'\u003c'))
    template = template.replace('__LOCKUP__', uri(IDENTITY / 'covryn-lockup-light.svg','image/svg+xml'))
    template = template.replace('__FAVICON__', uri(IDENTITY / 'favicon.svg','image/svg+xml'))
    template = template.replace('__PHOTO__',uri(ROOT / 'cups-detected.jpg','image/jpeg'))
    template = template.replace('/* script */',(ROOT / 'viewer.js').read_text(encoding='utf-8'))
    write_page(destination, template)
