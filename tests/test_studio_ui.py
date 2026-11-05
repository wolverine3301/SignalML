"""Studio front-end contract tests — CPU-only, offline, no browser and no model.

The page itself is plain files under ``signalml/studio/static/``; what is testable from
Python is the server half of that contract: it serves the files (and only the files), the
routes the front-end calls exist, and the model-dependent verbs answer 501 with a
machine-readable ``needs`` instead of pretending (docs/STUDIO_UI.md §10). The visual
behaviour was checked by hand in a browser, not here.
"""

from __future__ import annotations

import http.client
import json
import re
import threading
from pathlib import Path

import pytest

from signalml.studio import api
from signalml.studio.api import CHECKPOINT_POINTER, PCA_LABELS_PATH
from signalml.studio.server import STATIC_DIR, StudioServer

CKPT_A = "a91f4c2e" * 8
CKPT_B = "b72d0e11" * 8


@pytest.fixture()
def bare_root(tmp_path) -> Path:
    root = tmp_path / "dr"
    root.mkdir()
    return root


def _pin(root: Path, checkpoint: str = CKPT_A) -> None:
    pointer = root / CHECKPOINT_POINTER
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(checkpoint, encoding="utf-8")


@pytest.fixture()
def serve(bare_root):
    srv = StudioServer(bare_root, port=0, profile_name="prod")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


def _call(port, method, path, body=None, *, raw: bytes | None = None):
    """Returns (status, content_type, body bytes). `path` is sent as-is (no normalising)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        payload = raw if raw is not None else (
            None if body is None else json.dumps(body).encode())
        conn.request(method, path, body=payload,
                     headers={"Content-Type": "application/json"} if payload else {})
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type", ""), resp.read()
    finally:
        conn.close()


def _json(port, method, path, body=None):
    status, _, data = _call(port, method, path, body)
    return status, json.loads(data)


# ---------------------------------------------------------------------- static files


def test_index_is_served_with_the_shell_mount_points(serve):
    status, ctype, body = _call(serve, "GET", "/")
    page = body.decode()
    assert status == 200 and ctype.startswith("text/html")
    for mount in ('id="topbar"', 'id="rail"', 'id="screen"', 'id="transport"'):
        assert mount in page, f"shell needs {mount}"
    assert 'type="module"' in page


def test_static_assets_have_the_right_content_types(serve):
    for path, expected in [
        ("/static/css/tokens.css", "text/css"),
        ("/static/js/main.js", "text/javascript"),
    ]:
        status, ctype, body = _call(serve, "GET", path)
        assert status == 200 and ctype.startswith(expected), path
        assert body


def test_static_only_serves_files_inside_the_static_dir(serve):
    for path in [
        "/static/../api.py",
        "/static/js/../../server.py",
        "/static/%2e%2e/api.py",
        "/static/js/../../../../../../etc/passwd",
        "/static/",
        "/static/js",
        "/static/nope.js",
    ]:
        status, _, body = _call(serve, "GET", path)
        assert status == 404, path
        assert b"RIFF" not in body and b"import" not in body[:200]


def test_static_refuses_extensions_that_are_not_frontend_assets(serve):
    # A stray file dropped in the folder must not become servable just by existing.
    stray = STATIC_DIR / "stray.py"
    stray.write_text("secret = 1\n", encoding="utf-8")
    try:
        status, _, _ = _call(serve, "GET", "/static/stray.py")
    finally:
        stray.unlink()
    assert status == 404


def test_every_module_import_and_stylesheet_resolves(serve):
    """A renamed or missing file would otherwise show up only as a blank page."""
    page = _call(serve, "GET", "/")[2].decode()
    wanted = set(re.findall(r'(?:href|src)="(/static/[^"]+)"', page))
    assert wanted, "index.html should reference its assets"

    for js in STATIC_DIR.rglob("*.js"):
        text = js.read_text(encoding="utf-8")
        for rel in re.findall(r'from "(\.{1,2}/[^"]+)"', text):
            target = (js.parent / rel).resolve()
            assert target.is_file(), f"{js.name} imports missing {rel}"
            wanted.add("/static/" + target.relative_to(STATIC_DIR).as_posix())
    for path in sorted(wanted):
        assert _call(serve, "GET", path)[0] == 200, path


def test_screens_registry_names_the_four_rail_destinations():
    registry = (STATIC_DIR / "js" / "screens" / "index.js").read_text(encoding="utf-8")
    assert re.findall(r'id: "(\w+)"', registry) == ["lab", "perform", "edit", "bank"]


def test_the_frontend_only_calls_routes_the_server_has(serve):
    """api.js is the one module that talks to the server; every route it names must exist.

    The router answers an unknown path with ``no route <path>``; any other answer (even a
    404 for a score file that does not exist) means the route is there. That catches the
    front-end and server drifting apart without needing a browser.
    """
    source = (STATIC_DIR / "js" / "api.js").read_text(encoding="utf-8")
    calls = re.findall(r'request\("(GET|PUT|POST)", [`"](/api/[^`"]*)[`"]', source)
    assert len(calls) >= 8, "expected the Voice Lab's verbs to be listed in api.js"
    for method, path in calls:
        path = re.sub(r"\$\{query\([^)]*\)\}", "score=x", path)
        path = re.sub(r"\$\{[^}]*\}", "x", path)
        _, _, body = _call(serve, method, path, {} if method != "GET" else None)
        assert b"no route" not in body, f"{method} {path} has no route"


# ------------------------------------------------------------------------ PCA labels


def test_pca_labels_need_a_checkpoint(bare_root):
    assert api.read_pca_labels(bare_root).checkpoint is None
    with pytest.raises(api.NeedsCheckpoint):
        api.set_pca_label(bare_root, 0, "brightness")
    assert not (bare_root / PCA_LABELS_PATH).exists(), "nothing written for a refused edit"


def test_pca_label_round_trip_and_clear(bare_root):
    _pin(bare_root)
    api.set_pca_label(bare_root, 2, "  weight ")
    api.set_pca_label(bare_root, 0, "brightness")
    assert api.read_pca_labels(bare_root).labels == {"0": "brightness", "2": "weight"}

    api.set_pca_label(bare_root, 2, "")  # an empty label un-names the axis
    assert api.read_pca_labels(bare_root).labels == {"0": "brightness"}
    api.set_pca_label(bare_root, 0, None)
    assert api.read_pca_labels(bare_root).labels == {}
    on_disk = json.loads((bare_root / PCA_LABELS_PATH).read_text(encoding="utf-8"))
    assert on_disk["checkpoints"] == {}, "an emptied checkpoint leaves no empty entry"


def test_pca_labels_belong_to_one_checkpoint(bare_root):
    """The PCA basis is recomputed per checkpoint, so 'axis 2' does not carry across."""
    _pin(bare_root, CKPT_A)
    api.set_pca_label(bare_root, 1, "air")
    _pin(bare_root, CKPT_B)
    assert api.read_pca_labels(bare_root).labels == {}
    api.set_pca_label(bare_root, 1, "chest")
    _pin(bare_root, CKPT_A)
    assert api.read_pca_labels(bare_root).labels == {"1": "air"}


@pytest.mark.parametrize("axis", [-1, api.MAX_PCA_AXES, 1.5, "2", None, True])
def test_pca_label_rejects_bad_axes(bare_root, axis):
    _pin(bare_root)
    with pytest.raises(ValueError):
        api.set_pca_label(bare_root, axis, "x")


@pytest.mark.parametrize("label", ["x" * (api.MAX_PCA_LABEL_CHARS + 1), "bad\nlabel", "nul\x00"])
def test_pca_label_rejects_bad_labels(bare_root, label):
    _pin(bare_root)
    with pytest.raises(ValueError):
        api.set_pca_label(bare_root, 0, label)


def test_pca_label_write_is_atomic_and_repairs_a_mangled_file(bare_root):
    _pin(bare_root)
    path = bare_root / PCA_LABELS_PATH
    path.parent.mkdir(parents=True)
    path.write_text("{ not json", encoding="utf-8")
    assert api.read_pca_labels(bare_root).labels == {}  # reads as "no labels", never raises

    api.set_pca_label(bare_root, 0, "air")
    assert json.loads(path.read_text(encoding="utf-8"))["checkpoints"][CKPT_A] == {"0": "air"}
    assert not list(path.parent.glob("*.tmp")), "temp file must not be left behind"


def test_pca_labels_over_http(serve, bare_root):
    status, body = _json(serve, "GET", "/api/pca-labels")
    assert (status, body["checkpoint"], body["labels"]) == (200, None, {})
    assert body["cli"] is None, "no CLI exists yet; the API says so rather than inventing one"

    status, body = _json(serve, "PUT", "/api/pca-labels", {"axis": 1, "label": "air"})
    assert status == 409 and body["needs"] == "checkpoint"

    _pin(bare_root)
    status, body = _json(serve, "PUT", "/api/pca-labels", {"axis": 1, "label": "air"})
    assert status == 200 and body["labels"] == {"1": "air"} and body["checkpoint"] == CKPT_A
    assert _json(serve, "GET", "/api/pca-labels")[1]["labels"] == {"1": "air"}

    status, _ = _json(serve, "PUT", "/api/pca-labels", {"axis": 99, "label": "x"})
    assert status == 422
    status, _ = _json(serve, "PUT", "/api/pca-labels", {"axis": 1, "label": 7})
    assert status == 422
    status, _, _ = _call(serve, "PUT", "/api/pca-labels", raw=b"not json")
    assert status == 400


# ------------------------------------------------------------------ pending (501) verbs


@pytest.mark.parametrize("path,verb", [
    ("/api/render", "render"),
    ("/api/voices", "voice_save"),
    ("/api/voices/aurora/reproject", "reproject"),
])
def test_model_dependent_verbs_say_what_they_need(serve, bare_root, path, verb):
    status, body = _json(serve, "POST", path, {"anything": 1})
    assert status == 501 and body["verb"] == verb
    assert body["needs"] == "checkpoint"
    assert "checkpoint" in body["error"]

    _pin(bare_root)  # a checkpoint alone is not enough: the renderer is P8
    status, body = _json(serve, "POST", path, {})
    assert status == 501 and body["needs"] == "renderer"
    assert "P8" in body["error"]


def test_pending_verbs_still_validate_the_body(serve):
    status, _, _ = _call(serve, "POST", "/api/render", raw=b"[1, 2]")
    assert status == 400, "a non-object body is a client error, not a 501"


def test_unknown_post_routes_stay_404(serve):
    assert _call(serve, "POST", "/api/nope", {})[0] == 404
    assert _call(serve, "POST", "/api/voices/aurora/elsewhere", {})[0] == 404


def test_the_queue_is_still_an_honest_501(serve):
    status, body = _json(serve, "GET", "/api/queue")
    assert status == 501 and "P8" in body["error"]


def test_context_carries_what_the_top_bar_shows(serve, bare_root):
    status, ctx = _json(serve, "GET", "/api/context")
    assert status == 200
    for field in ("rig", "data_root", "data_root_exists", "audio_profile", "sample_rate",
                  "is_dev_profile", "checkpoint", "counts"):
        assert field in ctx, field
    assert ctx["audio_profile"] == "prod" and ctx["is_dev_profile"] is False
    assert ctx["checkpoint"] is None

    _pin(bare_root)
    assert _json(serve, "GET", "/api/context")[1]["checkpoint"] == CKPT_A


def test_server_start_still_works_via_the_cli_entry(bare_root):
    # `signalml studio serve` constructs StudioServer(data_root, host, port, profile_name=...)
    srv = StudioServer(bare_root, "127.0.0.1", 0, profile_name="dev")
    try:
        assert srv.server_address[1] > 0
    finally:
        srv.server_close()
