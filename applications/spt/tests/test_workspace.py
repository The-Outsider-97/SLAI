"""Integration checks with real native packages, SQLite journals and on-disk files."""
import io
from pathlib import Path
from threading import Event, Thread
from zipfile import ZipFile

import pytest

from applications.spt import share
from applications.spt.server import Studio, make_server
from applications.spt.workspace import Workspace
from applications.tools.errors import BadRequest, Conflict
from src.utils.sdrw import SDRWDocument
from src.utils.spt import SPTDocument

BOX = dict(x=0,y=0,width=80,height=45)
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="60" height="25"><rect width="20" height="8" fill="#227799"/></svg>'


def add(doc):
    return doc.add_shape(doc.query_slides()[0]["id"],BOX,text="Caf\u00e9")


def test_catalog_is_separate_from_deck_assets_and_instances(tmp_path):
    store = Workspace(tmp_path)
    drawing = SDRWDocument.new("Facade",unit="mm")
    drawing.add_polyline([(0,0),(50,100),(200,0)],closed=True)
    source = drawing.dumps()
    first = store.register("drawing.sdrw",source)
    second = store.register("icon.svg",SVG)
    assert first == store.register("copy.sdrw",source)
    store.manage(dict(action="rename",id=first,name="Elevation"))
    reopened = Workspace(tmp_path)
    assert len(reopened.entries()) == 2
    doc = SPTDocument.new()
    s = doc.query_slides()[0]["id"]
    before = doc.revision
    with pytest.raises(BadRequest):
        reopened.insert(doc,s,[first,"missing"])
    assert doc.revision == before
    ids = reopened.insert(doc,s,[first,first,second],455,270)
    assert len(set(ids)) == 3 and doc.revision == before+1
    assert len({c["bounds"]["x"] for c in doc.compile_slide(s)["commands"]})>=2
    doc.undo()
    assert not doc.compile_slide(s)["commands"]
    doc.redo()
    for key in (first,second):
        reopened.manage(dict(action="remove",id=key))
    assert not reopened.entries()
    raw = doc.dumps()
    with ZipFile(io.BytesIO(raw)) as archive:
        assert sum(archive.read(k)==source for k in archive.namelist()) == 1
    portable = SPTDocument.from_bytes(raw)
    assert len(portable.compile_slide(s)["commands"])==3
    assert b"polyline" in portable.visual_asset(first)[1]
    web = share.show_data(portable)
    assert web["assets"][first].startswith("data:image/svg+xml;base64,")
    pptx,_ = portable.to_pptx()
    with ZipFile(io.BytesIO(pptx)) as archive:
        assert any(p.endswith(".svg") for p in archive.namelist())


def test_unchanged_disabled_and_stale_saves(tmp_path):
    app = Studio(SPTDocument.new(),data_dir=tmp_path)
    a = app.autosave
    a.flush(app.generation)
    assert not a.store.history()
    a.settings["enabled"] = False
    add(app.document)
    app.state()
    assert a.timer is None
    a.flush(app.generation)
    assert not a.store.history()
    with pytest.raises(Conflict):
        a.flush(app.generation,True,app.document.revision-1)
    raw = a.flush(app.generation,True,app.document.revision)
    assert raw == app.document.dumps()
    previous = app.generation
    app.replace(SPTDocument.new())
    with pytest.raises(Conflict):
        a.flush(previous,True,app.document.revision)
    assert a.store.recover(previous,True).dumps() == raw


def test_recovery_retains_last_manual_and_skips_damaged_newest(tmp_path):
    app = Studio(SPTDocument.new(),data_dir=tmp_path)
    a, session = app.autosave, app.generation
    a.settings["retention"] = 2
    manual = a.flush(session,True)
    versions = []
    for _ in range(4):
        add(app.document)
        a.flush(session)
        versions.append(app.document.dumps())
    other = Workspace(tmp_path)
    assert len(other.history())==3
    assert other.recover(session,True).dumps()==manual
    assert other.recover(session).dumps()==versions[-1]
    with other.db() as db:
        db.execute("UPDATE snapshots SET source=? WHERE revision=?",(b"incomplete",app.document.revision))
    assert other.recover(session).dumps()==versions[-2]
    with pytest.raises(BadRequest):
        other.recover(session,revision=app.document.revision)
    other.discard(session)
    assert not other.history()


def test_file_requires_explicit_write_and_respects_external_edits(tmp_path):
    path = tmp_path/"deck.spt"
    SPTDocument.new().save(path)
    original = path.read_bytes()
    with pytest.raises(BadRequest):
        Studio(SPTDocument.open(path),data_dir=tmp_path,write_file=True)
    app = Studio(SPTDocument.open(path,mode="write"),data_dir=tmp_path,write_file=True)
    add(app.document)
    app.autosave.flush(app.generation)
    assert path.read_bytes()==app.document.dumps()
    assert app.autosave.store.recover(app.generation,True).dumps()==original
    external = SPTDocument.new("Changed elsewhere").dumps()
    path.write_bytes(external)
    add(app.document)
    app.autosave.flush(app.generation)
    assert path.read_bytes()==external
    assert app.autosave.error and app.autosave.saved < app.document.revision
    assert app.autosave.store.recover(app.generation).dumps()==app.document.dumps()
    assert not list(tmp_path.glob(".spt-*.tmp"))


def test_failed_replace_preserves_original_and_allows_retry(tmp_path,monkeypatch):
    path = tmp_path/"deck.spt"
    SPTDocument.new().save(path)
    original = path.read_bytes()
    app = Studio(SPTDocument.open(path,mode="write"),data_dir=tmp_path,write_file=True)
    add(app.document)
    def interrupted(*args):
        raise OSError("drive unavailable")
    with monkeypatch.context() as patch:
        patch.setattr("applications.spt.workspace.os.replace",interrupted)
        app.autosave.flush(app.generation)
    assert app.autosave.error and path.read_bytes()==original
    assert not list(tmp_path.glob(".spt-*.tmp"))
    app.autosave.flush(app.generation)
    assert not app.autosave.error and path.read_bytes()==app.document.dumps()


def test_concurrent_edit_never_publishes_stale_file(tmp_path,monkeypatch):
    path = tmp_path/"deck.spt"
    SPTDocument.new().save(path)
    original = path.read_bytes()
    app = Studio(SPTDocument.open(path,mode="write"),data_dir=tmp_path,write_file=True)
    add(app.document)
    a = app.autosave
    entered, finish = Event(), Event()
    record = a.store.record
    def held(*args):
        entered.set()
        assert finish.wait(5)
        return record(*args)
    monkeypatch.setattr(a.store,"record",held)
    thread = Thread(target=a.flush,args=(app.generation,))
    thread.start()
    assert entered.wait(5)
    with app.lock:
        add(app.document)
    finish.set()
    thread.join(5)
    assert not thread.is_alive() and a.timer
    a.timer.cancel()
    assert path.read_bytes()==original and a.saved < app.document.revision
    a.flush(app.generation)
    assert path.read_bytes()==app.document.dumps()


def test_graceful_exit_flushes_debounced_changes(tmp_path):
    server = make_server(SPTDocument.new(),token="local-test",data_dir=tmp_path)
    app = server.app
    add(app.document)
    app.state()
    server.server_close()
    assert Workspace(tmp_path).recover(app.generation).dumps()==app.document.dumps()


def test_demo_survives_roundtrip_and_exports():
    path = Path(__file__).parents[1]/"examples"/"authoring-motion.spt"
    doc = SPTDocument.open(path)
    # Compressed bytes depend on the zlib build, so compare the content, not the file bytes.
    again = SPTDocument.from_bytes(doc.dumps())
    assert again.dumps()==doc.dumps()
    assert again.revision==doc.revision
    web = share.show_data(doc)
    assert len(web["slides"])==3
    assert len(web["assets"])==2
    moving = web["slides"][1]
    for index in (0,30,60,90):
        expected = doc.compile_slide(moving["id"],time_seconds=index/30)
        assert moving["segments"][0]["frames"][index]==share.frame_parts(expected)
    raw,_ = doc.to_pptx()
    with ZipFile(io.BytesIO(raw)) as archive:
        assert archive.testzip() is None
        from xml.etree import ElementTree as ET
        for name in archive.namelist():
            if name.endswith((".xml",".rels",".svg")):
                ET.fromstring(archive.read(name))
        assert b"<a:custGeom>" in archive.read("ppt/slides/slide2.xml")


def test_restart_after_process_exit_during_next_sqlite_write(tmp_path):
    import subprocess
    import sys

    child = """
import os, sys
from pathlib import Path
from applications.spt.server import Studio
from src.utils.spt import SPTDocument
app = Studio(SPTDocument.new("Pavilion"),data_dir=Path(sys.argv[1]))
s=app.document.query_slides()[0]["id"]
app.document.add_shape(s,dict(x=0,y=0,width=160,height=80),text="Committed")
app.state()
app.autosave.timer.join(10)
assert app.autosave.saved == app.document.revision and app.autosave.stamp
with app.autosave.store.db() as db:
    db.execute("UPDATE snapshots SET source=?", (b"incomplete",))
    os._exit(17)
"""
    result = subprocess.run([sys.executable,"-B","-c",child,str(tmp_path)],timeout=25)
    assert result.returncode==17
    store = Workspace(tmp_path)
    row, = store.history()
    restored = store.recover(row["session"])
    s = restored.query_slides()[0]["id"]
    assert restored.compile_slide(s)["commands"][0]["payload"]["paragraphs"][0]["runs"][0]["text"]=="Committed"


def test_recovery_settings_are_local_and_retained(tmp_path):
    app = Studio(SPTDocument.new(),data_dir=tmp_path)
    assert app.autosave.settings["interval"] == 60
    for interval in (30,60,300,600,900,1800,3600):
        app.autosave.store.prefs.update(dict(interval=interval,enabled=False,retention=8,startup=False))
        other = Studio(SPTDocument.new(),data_dir=tmp_path)
        assert other.autosave.settings == dict(interval=interval,enabled=False,retention=8,startup=False,restore=False,home=True)
    assert app.document.inspect()["assets"]==0
    assert not app.autosave.store.history()
