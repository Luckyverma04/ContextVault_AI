"""Browser -> authenticated FastAPI -> isolated PostgreSQL -> original object."""
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time
import uuid

import pytest
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pypdf import PdfWriter
from sqlalchemy.orm import Session
import uvicorn

from app.api import main
from app.auth.security import PasswordHasher
from app.core.config import Settings
from app.db.models import Conversation, Document, Message, UploadJob, User
from tests.pg_support import schema_engine


@pytest.mark.skipif(os.getenv("RUN_CITATION_BROWSER") != "1", reason="dedicated browser integration job")
def test_authenticated_citations_in_browser(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    pdf = PdfWriter()
    pdf.add_blank_page(width=90, height=120)
    pdf.add_blank_page(width=150, height=100)
    pdf.write(tmp_path / "brief.pdf")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:r=10",
                    "-t", "4", "-c:v", "libvpx", str(tmp_path / "clip.webm")], check=True)
    password = secrets.token_urlsafe(24)
    settings = Settings(auth_jwt_secret=secrets.token_urlsafe(32), object_storage_path=tmp_path)
    with schema_engine() as engine, Session(engine) as seed:
        owner = User(email="owner@example.test", password_hash=PasswordHasher().hash(password))
        other = User(email="other@example.test", password_hash=owner.password_hash, is_admin=True)
        seed.add_all([owner, other])
        seed.flush()
        thread = Conversation(owner_id=owner.id, title="Project references")
        seed.add(thread)
        seed.flush()
        citations = []
        for ref, name, kind in [(1, "brief.pdf", "pdf"), (2, "clip.webm", "video"), (3, "legacy.pdf", "pdf")]:
            metadata = {}
            if ref < 3:
                job = UploadJob(id=uuid.uuid4(), owner_id=owner.id, object_key=name, original_name=name,
                                size_bytes=(tmp_path / name).stat().st_size, status="READY")
                seed.add(job)
                metadata["preview_upload_job"] = str(job.id)
            doc = Document(file_id=name, root_file_id=name, name=name, source_type=name.split(".")[-1],
                           owner_id=owner.id, sha256=str(ref) * 64, status="indexed", extra_metadata=metadata)
            seed.add(doc)
            citations.append(dict(ref=ref, title=name, file_id=name, score=1, start=2, source_type=kind,
                                  locator_label="p. 2" if ref != 2 else ""))
        seed.add(Message(conversation_id=thread.id, role="assistant", content="See [1], [2] and [3].", citations=citations))
        seed.commit()

        def db_session():
            with Session(engine) as session:
                yield session

        host = FastAPI()
        host.mount("/api", main.app)
        host.mount("/", StaticFiles(directory=dist, html=True))
        overrides = main.app.dependency_overrides.copy()
        main.app.dependency_overrides.update({main.get_db_session: db_session, main.get_settings: lambda: settings})
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            server = uvicorn.Server(uvicorn.Config(host, log_level="warning"))
            runner = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            runner.start()
            try:
                for _ in range(100):
                    if server.started:
                        break
                    time.sleep(0.05)
                assert server.started
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(executable_path=os.getenv("CHROME_BIN") or None)
                    page = browser.new_page()
                    page.goto(url + "/#chat")
                    page.get_by_label("Email", exact=True).fill(owner.email)
                    page.get_by_label("Password", exact=True).fill(password)
                    page.get_by_role("button", name="Sign in").click()
                    expect(page.get_by_role("heading", name="Dashboard", exact=True)).to_be_visible()
                    page.get_by_label("Upload notifications").click()
                    expect(page.get_by_role("heading", name="Upload notifications")).to_be_visible()
                    page.get_by_label("Upload notifications").click()
                    page.get_by_role("link", name="History", exact=True).click()
                    page.get_by_role("button", name=thread.title).click()
                    page.get_by_role("button", name="Open citation 1: brief.pdf").click()
                    canvas = page.get_by_label("Cited page 2")
                    expect(canvas).to_be_visible()
                    assert canvas.evaluate("(c) => c.width / c.height") == 1.5
                    page.get_by_role("button", name="Close", exact=True).click()
                    page.get_by_role("button", name="[2] clip.webm", exact=False).click()
                    page.wait_for_function("Math.abs((document.querySelector('video')?.currentTime ?? 0) - 2) < 0.1")
                    page.get_by_role("button", name="Close", exact=True).click()
                    page.get_by_role("button", name="Open citation 3: legacy.pdf").click()
                    expect(page.get_by_role("alert")).to_contain_text("unavailable")
                    expect(page.get_by_role("dialog").get_by_text("p. 2", exact=True)).to_be_visible()
                    page.get_by_role("button", name="Close", exact=True).click()
                    page.get_by_role("link", name="Dashboard", exact=True).click()
                    expect(page.get_by_role("heading", name="Dashboard", exact=True)).to_be_visible()
                    token = page.request.post(url + "/api/auth/login", data={"email": other.email, "password": password}).json()["access_token"]
                    denied = page.request.get(url + "/api/documents/brief.pdf/preview", headers={"Authorization": f"Bearer {token}"})
                    assert denied.status == 404
                    browser.close()
            finally:
                server.should_exit = True
                runner.join(timeout=10)
                main.app.dependency_overrides.clear()
                main.app.dependency_overrides.update(overrides)
