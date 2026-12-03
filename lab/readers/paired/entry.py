"""Select the optional study opened by the atlas homepage."""
from html import escape
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

LAB = Path(__file__).resolve().parents[2]
ENTRY = LAB / "runs/paired-entry.html"
EMPTY_READER = Path(__file__).with_name("index.html")
STUDY_OUTPUT = LAB / "runs/paired-study"


def select_reader(page):
    target = escape(quote(os.path.relpath(page, ENTRY.parent), safe="/"), quote=True)
    html = (f'<!doctype html><html lang="fr"><meta charset="utf-8">'
            f'<meta http-equiv="refresh" content="0; url={target}">'
            f'<title>TruFor original · Neural Atlas</title>'
            f'<a href="{target}">Ouvrir le lecteur</a></html>\n')
    ENTRY.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=ENTRY.parent, delete=False) as stream:
        name = Path(stream.name)
        try:
            stream.write(html)
            stream.close()
            name.replace(ENTRY)
        finally:
            name.unlink(missing_ok=True)
