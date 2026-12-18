"""Check the metadata a crawler sees before JavaScript runs."""

from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from browser.social import write_page


class Head(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = {}

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "meta" and ("name" in fields or "property" in fields):
            key = fields.get("property", fields.get("name"))
            self.tags.setdefault(key, []).append(fields.get("content"))
        if tag == "link" and fields.get("rel") == "canonical":
            self.tags.setdefault("canonical", []).append(fields["href"])


class SocialTests(unittest.TestCase):
    def test_preview_cards(self):
        templates = {
            "index.html": "site/index.html", "crossing.html": "site/crossing.html",
            "replay.html": "replay/page.html", "whitepaper.html": "paper/index.html",
        }
        base = "https://abinavmoto.github.io/Covryn/"
        titles = set()
        with TemporaryDirectory() as directory:
            for page, template in templates.items():
                source = Path(__file__).parent / template
                target = Path(directory) / page
                write_page(target, source.read_text(encoding="utf-8"))
                head = Head()
                head.feed(target.read_text(encoding="utf-8").split("</head>")[0])
                tags = head.tags
                url = base if page == "index.html" else base + page
                self.assertEqual(tags["canonical"], [url])
                self.assertEqual(tags["og:url"], [url])
                self.assertEqual(tags["twitter:card"], ["summary_large_image"])
                for field in ("title", "description", "image", "image:alt"):
                    values = tags["og:" + field]
                    self.assertEqual(len(values), 1)
                    self.assertTrue(values[0])
                    self.assertEqual(tags["twitter:" + field], values)
                self.assertEqual(tags["og:image"], [base + "social-preview.png"])
                self.assertTrue((target.parent / "social-preview.png").is_file())
                titles.update(tags["og:title"])
        self.assertEqual(len(titles), len(templates))
