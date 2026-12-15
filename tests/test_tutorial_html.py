# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib
import json
import unittest
from html.parser import HTMLParser
from pathlib import Path
from types import ModuleType

_TUTORIALS = Path(__file__).resolve().parents[1] / "tutorials"


def _import_nbconvert() -> ModuleType | None:
    # The template uses nbconvert 6+ template directories and the Lab template.
    try:
        nbconvert = importlib.import_module("nbconvert")
    except ImportError:
        return None
    if int(nbconvert.__version__.split(".")[0]) < 6:
        return None
    return nbconvert


class _ImageTags(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.images: list[list[tuple[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            self.images.append(attrs)


class TutorialHtmlTemplateTest(unittest.TestCase):
    @unittest.skipUnless(_import_nbconvert() is not None, "requires nbconvert >= 6")
    def test_balance_lab_template_adds_chart_alt_text(self) -> None:
        nbconvert = _import_nbconvert()
        assert nbconvert is not None
        v4 = importlib.import_module("nbformat.v4")
        image_png = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/"
            "kxoAAAAASUVORK5CYII="
        )
        cell_alt = 'Density curves for groups "A" & <B>.'
        output_alt = "An outcome density curve on the adjusted sample."
        cells = [
            v4.new_code_cell(
                metadata={"alt": cell_alt},
                outputs=[
                    v4.new_output(
                        "display_data",
                        data={"image/png": image_png},
                        metadata={"image/png": {"width": 320}},
                    ),
                    v4.new_output(
                        "display_data",
                        data={"image/png": image_png},
                        metadata={"image/png": {"alt": output_alt}},
                    ),
                ],
            ),
            v4.new_code_cell(
                outputs=[
                    v4.new_output("display_data", data={"image/png": image_png}),
                    v4.new_output(
                        "display_data",
                        data={
                            "application/vnd.plotly.v1+json": {"data": []},
                            "text/html": '<div id="plotly-chart">Interactive chart</div>',
                        },
                    ),
                ],
            ),
        ]
        templates = _TUTORIALS / "_templates"
        exporter = nbconvert.HTMLExporter(
            template_name="balance-lab", extra_template_basedirs=[str(templates)]
        )
        content, _ = exporter.from_notebook_node(v4.new_notebook(cells=cells))

        rendered = _ImageTags()
        rendered.feed(content)
        images = [
            attrs
            for attrs in rendered.images
            if dict(attrs).get("src") == f"data:image/png;base64,{image_png}"
        ]
        self.assertEqual(len(images), 3)
        alt_values = [
            [value for name, value in attrs if name == "alt"] for attrs in images
        ]
        # Exactly one alt per image. nbconvert 7 gives an image without a
        # description its own placeholder; the template adds nothing to it.
        self.assertEqual(alt_values[:2], [[cell_alt], [output_alt]])
        self.assertIn(
            alt_values[2], ([], ["No description has been provided for this image"])
        )
        self.assertEqual(dict(images[0]).get("width"), "320")
        self.assertIn('<div id="plotly-chart">Interactive chart</div>', content)


class TutorialPlotlyExportTest(unittest.TestCase):
    def test_interactive_tutorials_load_plotly_before_plotting(self) -> None:
        # Without init_notebook_mode(), plotly's Jupyter renderer emits only its
        # JSON mimetype, which nbconvert's HTML export does not render.
        for name in ("balance_quickstart_new_api", "balance_diff_diff_brfss"):
            with self.subTest(notebook=name):
                notebook = json.loads(
                    (_TUTORIALS / f"{name}.ipynb").read_text(encoding="utf-8")
                )
                sources = [
                    "".join(cell["source"])
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code"
                ]
                setup = [
                    index
                    for index, source in enumerate(sources)
                    if "offline.init_notebook_mode()" in source
                ]
                plots = [
                    index
                    for index, source in enumerate(sources)
                    if ".plot(" in source or ".love_plot(" in source
                ]
                self.assertEqual(len(setup), 1)
                self.assertGreater(len(plots), 0)
                self.assertLess(setup[0], plots[0])
