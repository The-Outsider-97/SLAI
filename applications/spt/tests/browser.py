"""Run with python -m applications.spt.tests.browser. Requires Node Playwright and Chrome."""
from contextlib import contextmanager
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from PIL import Image
from applications.spt.server import make_server
from applications.spt import share
from src.utils.sdrw import SDRWDocument
from src.utils.spt import SPTDocument


@contextmanager
def serve(root, doc=None):
    server = make_server(doc or SPTDocument.new(), token="spt-browser-test", data_dir=root)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.base_url+"/?token=spt-browser-test"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def review_deck():
    doc = SPTDocument.new("Review")
    first = doc.query_slides()[0]["id"]
    doc.add_shape(first, dict(x=90, y=80, width=410, height=200), text="This is an examplle.")
    second = doc.add_slide("Conclusion")
    doc.apply([dict(op="update_slide", slide_id=second, updates={"notes": ["Contact test@example.com"]})])
    return doc


def morph_deck():
    doc = SPTDocument.new("Morph workshop")
    first = doc.query_slides()[0]["id"]
    doc.add_shape(first, dict(x=90, y=140, width=200, height=180), style={"fill":"#126754"})
    doc.add_shape(first, dict(x=400, y=140, width=180, height=180), shape="ellipse", style={"fill":"#245abc"})
    doc.add_text(first, "O", dict(x=650, y=120, width=220, height=240), style={"font_size":170})
    second = doc.add_slide("After")
    doc.add_text(second, "A", dict(x=110, y=100, width=230, height=255), style={"font_size":180})
    doc.add_shape(second, dict(x=520, y=130, width=240, height=200), shape="triangle")
    return doc


def run(agents=False):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        script = str(Path(__file__).with_suffix(".cjs"))
        if agents:
            with serve(root, review_deck()) as url:
                subprocess.run(["node", script, url, str(root), "agents"], check=True, timeout=300)
            return
        drawing = SDRWDocument.new("Facade",unit="mm")
        drawing.add_polyline([(0,0),(60,110),(145,0)],closed=True)
        (root/"roof.sdrw").write_bytes(drawing.dumps())
        Image.new("RGB",(200,100),"#009a74").save(root/"garden.png")
        app = Path(__file__).parents[1]
        example = SPTDocument.open(app/"examples"/"authoring-motion.spt")
        html,_,_ = share.build(example,"web",options={},client_dir=app/"dist")
        (root/"courtyard.html").write_bytes(html)
        show = SPTDocument.from_bytes(example.dumps())
        show.apply([dict(op="update_slide",slide_id=show.query_slides()[0]["id"],
                         updates={"notes":["Presenter-only notes"]})])
        morph = SPTDocument.open(app/"examples"/"morph-studio.spt")
        (root/"morph.html").write_bytes(share.build(morph,"web",options={},client_dir=app/"dist")[0])
        with serve(root/"morph", morph_deck()) as url:
            subprocess.run(["node", script, url, str(root), "morph"], check=True, timeout=100)
        for stage in ("show", "author", "restart", "web", "review"):
            deck = show if stage == "show" else review_deck() if stage == "review" else None
            with serve(root / "checks" if stage == "review" else root, deck) as url:
                subprocess.run(["node", script, url, str(root), stage], check=True, timeout=100)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", action="store_true", help="Exercise the real SLAI agents in a test checkout")
    run(parser.parse_args().agents)
