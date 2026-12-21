"""API, job queue, timing and live-stream integration tests."""

import io
import time
from pathlib import Path

import cv2
import pytest
from conftest import needs_person_model
from fastapi.testclient import TestClient
from synth import bus_with_bibs


@pytest.fixture()
def client(settings):
    from bibtracker.api.app import create_app

    app = create_app(settings, start_workers=False)
    with TestClient(app) as c:
        yield c


def _event(client, **kw):
    r = client.post("/api/events", json={"name": "City Marathon", "gun_time": 1000.0, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def test_health_and_system(client):
    assert client.get("/api/health").json()["status"] == "ok"
    sysinfo = client.get("/api/system").json()
    assert "models" in sysinfo and sysinfo["models"]["text_ocr"]["available"]


def test_event_crud_and_validation(client):
    ev = _event(client)
    assert ev["checkpoints"][0]["is_finish"]
    r = client.post("/api/events", json={"name": "x", "pipeline": {"bib": {"bogus": 1}}})
    assert r.status_code == 422
    r = client.patch(f"/api/events/{ev['id']}", json={"pipeline": {"bib": {"max_length": 5}}})
    assert r.status_code == 200 and r.json()["pipeline"]["bib"]["max_length"] == 5
    assert client.get("/api/events/999").status_code == 404


def test_start_list_import_aliases_and_dupes(client):
    ev = _event(client)
    csv_data = "Bib Number;First Name;Last Name;Sex;Age Group;Wave Start\n101;Ann;Lee;F;F30;0:05:00\n102;Bo;Ng;M;M40;\n101;dup;x;F;;\n;empty;;;;\n"
    r = client.post(f"/api/events/{ev['id']}/participants/import",
                    files={"file": ("start.csv", csv_data.encode(), "text/csv")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["added"] == 2 and d["skipped_duplicates"] == 1 and d["error_count"] == 1
    items = client.get(f"/api/events/{ev['id']}/participants").json()["items"]
    ann = next(p for p in items if p["bib"] == "101")
    assert ann["name"] == "Ann Lee" and ann["wave_start"] == pytest.approx(1300.0)


def test_manual_passages_results_ranks_and_corrections(client):
    ev = _event(client)
    eid = ev["id"]
    fin = ev["checkpoints"][0]["id"]
    for bib, name, g in (("1", "A", "F"), ("2", "B", "M"), ("3", "C", "F")):
        client.post(f"/api/events/{eid}/participants", json={"bib": bib, "name": name, "gender": g})
    for bib, t in (("2", 4600.0), ("1", 4500.0), ("3", 4700.0)):
        assert client.post(f"/api/events/{eid}/passages", json={"checkpoint_id": fin, "bib": bib, "time": t}).status_code == 201
    res = client.get(f"/api/events/{eid}/results").json()
    assert [r["bib"] for r in res["results"]] == ["1", "2", "3"]
    assert res["results"][0]["elapsed_str"] == "0:58:20.00"
    assert res["results"][2]["gender_rank"] == 2
    # correct a misread bib
    pid = res["results"][2]["passage_id"]
    r = client.patch(f"/api/passages/{pid}", json={"bib": "9"})
    assert r.json()["status"] == "corrected"
    csv_text = client.get(f"/api/events/{eid}/results.csv").text
    assert csv_text.splitlines()[0].startswith("rank,bib")


def test_passage_dedupe(settings):
    from bibtracker.db.session import init_db, session_scope
    from bibtracker.services.timing import NewPassage, record_passage

    init_db(settings.resolved_database_url)
    with session_scope() as s:
        a = record_passage(s, NewPassage(None, None, "55", 100.0, confirmed=False, confidence=0.4), 30)
        b = record_passage(s, NewPassage(None, None, "55", 105.0, confirmed=True, confidence=0.9), 30)
        c = record_passage(s, NewPassage(None, None, "55", 95.0, confirmed=False, confidence=0.5), 30)
        d = record_passage(s, NewPassage(None, None, "55", 500.0), 30)  # outside the window: new lap
        assert (a.status, b.status, c.status, d.status) == ("duplicate", "duplicate", "auto", "auto")
        assert c.confirmed and c.confidence == 0.9  # earliest time, strongest evidence


def test_input_path_security(client, settings, tmp_path):
    outside = tmp_path / "secret"
    outside.mkdir()
    r = client.post("/api/jobs", json={"inputs": [str(outside)]})
    assert r.status_code == 400
    r = client.post("/api/jobs", json={"inputs": ["../../etc"]})
    assert r.status_code == 400
    for evil in ("/api/files/%2e%2e/%2e%2e/%2e%2e/etc/passwd", "/api/files/..%2f..%2f..%2fetc%2fpasswd",
                 "/api/files//etc/passwd"):
        r = client.get(evil)
        assert r.status_code == 404 and "root:" not in r.text, evil


def test_api_key_enforced(settings):
    from bibtracker.api.app import create_app

    settings.api_key = "s3cret"
    with TestClient(create_app(settings, start_workers=False)) as c:
        assert c.get("/api/events").status_code == 401
        assert c.get("/api/events", headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/api/health").status_code == 200


def test_upload_rejects_unsupported_and_zip_traversal(client):
    r = client.post("/api/uploads", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 400
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../../evil.jpg", cv2.imencode(".jpg", bus_with_bibs())[1].tobytes())
        z.writestr("ok/a.jpg", cv2.imencode(".jpg", bus_with_bibs())[1].tobytes())
    r = client.post("/api/uploads", files=[("files", ("b.zip", buf.getvalue(), "application/zip"))])
    assert r.status_code == 201, r.text
    root = Path(r.json()["path"])
    files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    assert sorted(files) == ["evil.jpg", "ok/a.jpg"]  # traversal stripped, kept inside batch


@needs_person_model
def test_photo_job_end_to_end_and_resume(client, settings):
    from bibtracker.db.models import Job, PhotoTag
    from bibtracker.db.session import session_scope
    from bibtracker.services.jobs import JobRunner, claim_next

    imgs = {"a.jpg": ("1234", "507", "A2045"), "b.jpg": ("88", "1234", "F-310"), "c.jpg": ("9", "77777", "4521")}
    files = [("files", (n, cv2.imencode(".jpg", bus_with_bibs(b))[1].tobytes(), "image/jpeg")) for n, b in imgs.items()]
    files.append(("files", ("broken.jpg", b"garbage", "image/jpeg")))
    up = client.post("/api/uploads", files=files).json()
    ev = _event(client)
    job = client.post("/api/jobs", json={"inputs": [up["batch"]], "event_id": ev["id"], "workers": 2}).json()
    assert job["status"] == "queued"

    # simulate a crash after one photo: pre-insert a tag, then run -> photo skipped
    with session_scope() as s:
        s.add(PhotoTag(job_id=job["id"], media="a.jpg", bib="1234", confidence=0.9, box=[]))
    jid = claim_next("test-worker", 30)
    assert jid == job["id"]
    JobRunner(settings, owner="test-worker").run(jid)

    j = client.get(f"/api/jobs/{jid}").json()
    assert j["status"] == "completed", j
    bibs = {b["bib"] for b in client.get(f"/api/jobs/{jid}/bibs").json() if b["bib"]}
    assert {"1234", "88", "F-310", "9", "77777", "4521"} <= bibs
    assert "507" not in bibs  # a.jpg was "already done" -> not reprocessed
    out = Path(j["output_dir"])
    assert (out / "bibs" / "1234" / "b.jpg").exists()
    assert (out / "photos.csv").exists() and (out / "bibs.csv").exists()
    photos = client.get(f"/api/jobs/{jid}/photos", params={"bib": "77777"}).json()
    assert photos and photos[0]["url"]
    assert client.get(photos[0]["url"]).status_code == 200
    z = client.get(f"/api/jobs/{jid}/download")
    assert z.status_code == 200 and z.headers["content-type"] == "application/zip"
    with session_scope() as s:
        assert s.get(Job, jid).lease_owner is None


def test_job_cancel_queued_and_retry(client, tmp_path, settings):
    img = settings.inbox_dir / "x.jpg"
    cv2.imwrite(str(img), bus_with_bibs())
    job = client.post("/api/jobs", json={"inputs": ["x.jpg"]}).json()
    assert client.post(f"/api/jobs/{job['id']}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/jobs/{job['id']}/retry").json()["status"] == "queued"


def test_expired_lease_requeued(settings):
    from bibtracker.db.models import Job
    from bibtracker.db.session import init_db, session_scope
    from bibtracker.services.jobs import claim_next

    init_db(settings.resolved_database_url)
    with session_scope() as s:
        s.add(Job(kind="photos", status="running", inputs=[], lease_owner="dead", lease_expires=time.time() - 5,
                  attempts=1))
    jid = claim_next("alive", 30)
    assert jid is not None
    with session_scope() as s:
        j = s.get(Job, jid)
        assert j.lease_owner == "alive" and j.attempts == 2


@needs_person_model
def test_video_job_passages_and_results(client, settings, pan_video):
    import shutil

    from bibtracker.services.jobs import JobRunner, claim_next

    shutil.copy(pan_video, settings.inbox_dir / "finish.mp4")
    ev = _event(client)
    for b in ("A2045", "507", "1234"):
        client.post(f"/api/events/{ev['id']}/participants", json={"bib": b})
    fin = ev["checkpoints"][0]["id"]
    r = client.post("/api/jobs", json={
        "inputs": ["finish.mp4"], "event_id": ev["id"], "checkpoint_id": fin, "clock_start": 4000.0,
        "geometry": {"line": {"p1": [0.5, 0], "p2": [0.5, 1], "direction": "negative"}},
    })
    assert r.status_code == 201, r.text
    jid = claim_next("w", 30)
    assert jid == r.json()["id"]
    JobRunner(settings, owner="w").run(jid)
    assert client.get(f"/api/jobs/{jid}").json()["status"] == "completed"
    res = client.get(f"/api/events/{ev['id']}/results").json()
    assert [r["bib"] for r in res["results"]] == ["A2045", "507", "1234"]
    assert 3000 < res["results"][0]["elapsed"] < 3004  # clock_start 4000 - gun 1000
    assert all(r["snapshot_url"] for r in res["results"])
    tracks = client.get(f"/api/jobs/{jid}/tracks").json()
    assert all(len(t["trajectory"]) > 5 for t in tracks if t["bib"])
    timeline = client.get(f"/api/events/{ev['id']}/bibs/507").json()
    assert timeline["passages"] and timeline["tracks"]
    assert (Path(settings.outputs_dir) / f"job_{jid}" / "passages.csv").exists()


@needs_person_model
def test_live_camera_from_replayed_file(client, settings, pan_video):
    ev = _event(client)
    fin = ev["checkpoints"][0]["id"]
    cam = client.post("/api/cameras", json={
        "event_id": ev["id"], "checkpoint_id": fin, "name": "Finish cam", "source_uri": str(pan_video),
        "max_fps": 20, "geometry": {"line": {"p1": [0.5, 0], "p2": [0.5, 1], "direction": "any"}},
    })
    assert cam.status_code == 201, cam.text
    cid = cam.json()["id"]
    assert client.post(f"/api/cameras/{cid}/start").status_code == 200
    deadline = time.time() + 30
    while time.time() < deadline:
        st = client.get(f"/api/cameras/{cid}").json()["runtime"]
        if st and st["state"] in ("ended", "error", "stopped"):
            break
        time.sleep(0.5)
    assert st["state"] == "ended", st
    assert client.get(f"/api/cameras/{cid}/snapshot.jpg").headers["content-type"] == "image/jpeg"
    ps = client.get(f"/api/events/{ev['id']}/passages").json()["items"]
    got = {p["bib"] for p in ps if p["bib"] and p["status"] == "auto"}
    assert {"A2045", "507", "1234"} <= got
    # live wall-clock times
    assert all(abs(p["time"] - time.time()) < 120 for p in ps)


def test_camera_validation(client):
    ev = _event(client)
    r = client.post("/api/cameras", json={"event_id": ev["id"], "name": "c", "source_uri": "notes.txt"})
    assert r.status_code == 400
    r = client.post("/api/cameras", json={"event_id": ev["id"], "name": "c", "source_uri": "rtsp://x/y",
                                          "geometry": {"line": {"p1": [0.2, 0.2], "p2": [0.2, 0.2]}}})
    assert r.status_code == 422


def test_recognize_endpoint(client):
    from bibtracker.vision.pipeline import model_status  # noqa: F401

    img = bus_with_bibs(("1234", "507", "A2045"))
    r = client.post("/api/recognize", files={"file": ("x.jpg", cv2.imencode(".jpg", img)[1].tobytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["annotated_jpeg_base64"]
    assert client.post("/api/recognize", files={"file": ("x.jpg", b"nope", "image/jpeg")}).status_code == 400
