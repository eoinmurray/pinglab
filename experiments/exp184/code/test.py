"""Non-simulating contract checks for the manuscript."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from pingstore.library import PingstoreError, operation_lock
from pingstore.live import read_stage, verify

from experiments.exp184.code import analyse, recipe
from experiments.exp184.report import figures

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"


def test_selection():
    cfg = recipe.configuration()
    assert len(cfg["sources"]) == 13
    cfg["sources"]["exp023"] = "exp023/live/analyse"
    with pytest.raises(ValueError):
        recipe.configuration(sources=cfg["sources"])
    assert recipe.configuration()["sources"]["exp023"] == "exp023-r024-analyse"


def test_lossless_spike_and_missing_value_round_trip(tmp_path):
    spikes = np.array([0, 1, 1, 0], dtype=np.uint8)
    analyse.save_coordinates(tmp_path, {"events": spikes, "missing": np.nan})
    restored = figures.load_coordinates(tmp_path)
    assert np.isnan(restored["missing"])
    np.testing.assert_array_equal(restored["events"], spikes)
    with pytest.raises(PingstoreError):
        analyse.save_coordinates(tmp_path, {"invalid": np.array([np.inf])})


def test_stream_seed_and_score_checks():
    rows = [
        dict(seed=seed, duration_ms=d, rate_hz=r, accuracy=0.5)
        for d, r in [(25, 25), (200, 25), (200, 0.5), (200, 5)]
        for seed in range(42, 45)
    ]
    fixture = dict(
        grid_per_seed=rows,
        plot_data=dict(rates=[0.5, 5, 25], durations=[25, 200], grid=[[0.5, 0.5]] * 3),
    )
    assert len(analyse.stream_accuracy(fixture)) == 4
    rows[0]["seed"] = 43
    with pytest.raises(PingstoreError):
        analyse.stream_accuracy(fixture)
    rows[0].update(seed=42, accuracy=1)
    with pytest.raises(PingstoreError):
        analyse.stream_accuracy(fixture)


def test_article():
    html = (REPORT / "index.html").read_text()
    assert re.findall('id="eq-([0-9]+)"', html) == list(map(str, range(1, 35)))
    assert html.count("<figure ") == 10
    assert len(re.findall(r"<table\b", html)) == 3
    assert "<h1>Manuscript</h1>" in html
    assert html.index('id="ai-disclosure"') < html.index('id="loc-3"')
    assert 'id="provenance"' not in html
    assert "COBA</th>" in html and "PING</th>" in html
    toc = html.split('<nav class="article-toc"', 1)[1].split("</nav>", 1)[0]
    body = html.split('<div class="article-body">', 1)[1]
    targets = re.findall(
        r'<(?:figure|h2|div class="table-wrap wide")[^>]* id="([^"]+)"', body
    )
    assert set(re.findall('href="#([^"]+)"', toc)) == set(targets)
    combined = toc.split("<h2>Figures and tables</h2>", 1)[1].split("</ol>", 1)[0]
    assert re.findall('href="#([^"]+)"', combined) == re.findall(
        r'<(?:figure|div class="table-wrap wide")[^>]* id="([^"]+)"', body
    )
    assert "fig-schematic" not in html and "<details>" not in toc
    for table in re.findall('<table class="text-table">(.*?)</table>', body, re.S):
        assert table.count("<td") == table.count('<td data-label="')
    assert not re.search('data-evidence="[^"]+"></span>', html)
    assert set(re.findall('href="#([^"]+)"', html)) <= set(
        re.findall(' id="([^"]+)"', html)
    )
    for name in figures.FIGURES:
        assert f"assets/figures/{name}.svg" in html
        for ext in figures.FORMATS:
            assert (REPORT / f"assets/figures/{name}.{ext}").stat().st_size > 0


def test_live_binding():
    slot = ROOT / "data/live"
    if not slot.exists():
        pytest.skip("Local stages are not distributed with the article")
    manifest = json.loads((REPORT / "assets/evidence.json").read_text())
    with operation_lock(slot.parent):
        assert verify(slot) == manifest["fingerprints"]
        analysis = read_stage(slot, "analyse")
        data, sources, parents = figures.read_evidence(
            analysis, read_stage(slot, "compute")
        )
        assert sources == manifest["source_analyses"]
        assert parents == manifest["upstream_compute_runs"]
        html = (REPORT / "index.html").read_text()
        assert (
            figures.bind_article(
                html, data, json.loads(analysis.file("numbers.json").read_text())
            )
            == html
        )
        raster = data["figure03"]["artificial"]["raster_selection"]
        assert (raster["original_index"], raster["label"], raster["predicted"]) == (
            3,
            0,
            0,
        )
