# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest


def test_tutorial_html_preserves_chart_alt_text() -> None:
    pytest.importorskip("nbconvert")
    from bs4 import BeautifulSoup
    from nbconvert import HTMLExporter
    from nbformat import v4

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
    templates = Path(__file__).resolve().parents[1] / "tutorials" / "_templates"
    exporter = HTMLExporter(
        template_name="balance-lab", extra_template_basedirs=[str(templates)]
    )
    content, _ = exporter.from_notebook_node(v4.new_notebook(cells=cells))

    rendered = BeautifulSoup(content, "html.parser")
    images = rendered.select(".jp-Notebook .jp-RenderedImage img")
    assert [image["alt"] for image in images] == [cell_alt, output_alt]
    assert images[0]["width"] == "320"
    assert images[0]["src"] == f"data:image/png;base64,{image_png}"
    assert rendered.select_one("#plotly-chart").get_text() == "Interactive chart"
