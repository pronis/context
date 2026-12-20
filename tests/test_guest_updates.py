"""The guest door's app updates: the owner's signed installer and its `latest.json`, served to
the guest list from one folder, and each check logged with the version the app reports."""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import httpx
import pytest

from context.guest_engines import login_tag
from context.guests import Gate, create_guest_app
from context.name import NAME

LOGIN = {"tailscale-user-login": "friend@github"}
SHARING = {"on": True, "models": ["model-a"], "guests": {"friend@github": {"daily_tokens": 100}}}
LATEST = {"version": "1.0.6", "platforms": {"windows-x86_64": {"signature": "s", "url": "u"}}}


@pytest.fixture
def folder(tmp_path):
    updates = tmp_path / "guest-updates"
    updates.mkdir()
    (updates / "latest.json").write_text(json.dumps(LATEST))
    (updates / "OpenJarvis_1.0.6_x64-setup.exe").write_bytes(b"MZ installer")
    (tmp_path / "secret.txt").write_text("outside the folder")
    return updates


@pytest.fixture
def door(config, sharing_file, folder):
    sharing_file.write_text(json.dumps(SHARING))
    model = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: pytest.fail("model hit")))
    return create_guest_app(replace(config, guest_updates=str(folder)), Gate(), model)


def talk(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ctx")


async def test_a_guest_gets_the_manifest_and_the_installer_and_the_check_is_logged(door, caplog):
    caplog.set_level(logging.INFO, logger="context.guests")
    async with talk(door) as guest:
        manifest = await guest.get("/updates/latest.json", headers=LOGIN,
                                   params={"current": "1.0.5"})  # fmt: skip
        installer = await guest.get("/updates/OpenJarvis_1.0.6_x64-setup.exe", headers=LOGIN)

    assert manifest.status_code == 200
    assert manifest.json() == LATEST
    assert installer.status_code == 200
    assert installer.content == b"MZ installer"
    assert f"guest app check: {login_tag('friend@github')} runs 1.0.5" in caplog.text
    assert "friend@github" not in caplog.text


async def test_a_manifest_is_never_answered_from_a_cache(door, folder):
    # The app asks the same URL each time: a cached manifest hid a release on the FP5 for days.
    (folder / "android.json").write_text(json.dumps({"version": "1.0.6", "url": "u"}))
    async with talk(door) as guest:
        names = ("latest.json", "android.json")
        manifests = [await guest.get(f"/updates/{n}", headers=LOGIN) for n in names]
        installer = await guest.get("/updates/OpenJarvis_1.0.6_x64-setup.exe", headers=LOGIN)

    assert [m.status_code for m in manifests] == [200, 200]
    assert [m.headers.get("cache-control") for m in manifests] == ["no-cache", "no-cache"]
    assert installer.headers.get("cache-control") is None


@pytest.mark.parametrize(
    "path",
    ["/updates/", "/updates/missing.exe", "/updates/../secret.txt", "/updates/%2E%2E/secret.txt",
     "/updates/..%2Fsecret.txt", "/updates/sub/latest.json"],
)  # fmt: skip
async def test_nothing_outside_the_folder_is_served(door, path):
    async with talk(door) as guest:
        answer = await guest.get(path, headers=LOGIN)

    assert answer.status_code == 404
    assert b"outside the folder" not in answer.content


async def test_a_non_guest_and_no_identity_get_no_update(door):
    async with talk(door) as stranger:
        no_login = await stranger.get("/updates/latest.json")
        other = await stranger.get("/updates/latest.json", headers={"tailscale-user-login": "x@y"})

    assert (no_login.status_code, other.status_code) == (401, 403)


async def test_no_folder_configured_serves_nothing(config, sharing_file):
    sharing_file.write_text(json.dumps(SHARING))
    app = create_guest_app(config, Gate(), httpx.AsyncClient())
    async with talk(app) as guest:
        answer = await guest.get("/updates/latest.json", headers=LOGIN)

    assert answer.status_code == 404


class Owner:
    async def is_owner(self, login):
        return login == "boss@github"

    async def page(self, origin):
        return False

    async def handle(self, request, login):
        pytest.fail("the owner's door answered an update")


async def test_the_owner_and_the_phone_app_read_android_json(config, sharing_file, folder):
    (folder / "android.json").write_text(json.dumps({"version": "1.0.9", "url": "u"}))
    sharing_file.write_text(json.dumps(SHARING))
    app = create_guest_app(replace(config, guest_updates=str(folder)), Gate(),
                           httpx.AsyncClient(), owner=Owner())  # fmt: skip
    app_origin = {"origin": "http://tauri.localhost"}
    async with talk(app) as phone:
        owner = await phone.get("/updates/android.json",
                                headers={"tailscale-user-login": "boss@github", **app_origin})
        guest = await phone.get("/updates/android.json", headers={**LOGIN, **app_origin})
        site = await phone.get("/updates/android.json", headers={**LOGIN, "origin": "https://evil.example"})

    assert owner.json() == guest.json() == {"version": "1.0.9", "url": "u"}
    opened = "access-control-allow-origin"
    assert owner.headers[opened] == guest.headers[opened] == "http://tauri.localhost"
    assert site.status_code == 200 and "access-control-allow-origin" not in site.headers


async def test_the_owner_build_reaches_only_the_owner(config, sharing_file, folder):
    (folder / "android.json").write_text(json.dumps({"version": "1.0.9", "url": "u"}))
    (folder / "android-owner.json").write_text(json.dumps({"version": "1.0.19", "url": "o"}))
    (folder / "HAI-OS-owner_1.0.19.apk").write_bytes(b"PK owner")
    sharing_file.write_text(json.dumps(SHARING))
    app = create_guest_app(replace(config, guest_updates=str(folder)), Gate(),
                           httpx.AsyncClient(), owner=Owner())  # fmt: skip
    boss = {"tailscale-user-login": "boss@github"}
    owners = ("android-owner.json", "HAI-OS-owner_1.0.19.apk")
    async with talk(app) as phone:
        guest = [(await phone.get(f"/updates/{n}", headers=LOGIN)).status_code
                 for n in (*owners, "android.json")]  # fmt: skip
        mine = [(await phone.get(f"/updates/{n}", headers=boss)).status_code for n in owners]

    assert guest == [404, 404, 200]
    assert mine == [200, 200]


@pytest.mark.parametrize(
    ("stable", "served"),
    [("OpenJarvis_latest_amd64.AppImage", b"ELF linux 1.0.7"),
     ("OpenJarvis_latest_amd64.deb", b"!<arch> deb 1.0.7"),
     ("OpenJarvis_latest_x64-setup.exe", b"MZ windows 1.0.7"),
     ("HAI-OS_latest.apk", b"PK android 1.0.7"),
     (f"{NAME}_latest_amd64.AppImage", b"ELF linux 1.0.7"),
     (f"{NAME}_latest_amd64.deb", b"!<arch> deb 1.0.7"),
     (f"{NAME}_latest_x64-setup.exe", b"MZ windows 1.0.7"),
     (f"{NAME}_latest.apk", b"PK android 1.0.7")],
)  # fmt: skip
async def test_a_stable_name_serves_what_the_manifest_names(door, folder, stable, served):
    # A link mailed to a guest outlives the release it was written in.
    files = {"linux-x86_64": "OpenJarvis_1.0.7_amd64.AppImage",
             "linux-x86_64-deb": "OpenJarvis_1.0.7_amd64.deb",
             "windows-x86_64": "OpenJarvis_1.0.7_x64-setup.exe"}  # fmt: skip
    url = "https://door.example:18710/updates/"
    platforms = {key: {"signature": "s", "url": url + name} for key, name in files.items()}
    (folder / "latest.json").write_text(json.dumps({"version": "1.0.7", "platforms": platforms}))
    android = {"version": "1.0.7", "url": url + "HAI-OS_1.0.7.apk"}
    (folder / "android.json").write_text(json.dumps(android))
    (folder / files["linux-x86_64"]).write_bytes(b"ELF linux 1.0.7")
    (folder / files["windows-x86_64"]).write_bytes(b"MZ windows 1.0.7")
    (folder / files["linux-x86_64-deb"]).write_bytes(b"!<arch> deb 1.0.7")
    (folder / "HAI-OS_1.0.7.apk").write_bytes(b"PK android 1.0.7")
    async with talk(door) as guest:
        answer = await guest.get(f"/updates/{stable}", headers=LOGIN)

    assert answer.status_code == 200
    assert answer.content == served


async def test_a_stable_name_whose_manifest_names_nothing_inside_the_folder_is_404(door, folder):
    escape = {"linux-x86_64": {"signature": "s", "url": "https://x/updates/../secret.txt"}}
    (folder / "latest.json").write_text(json.dumps({"version": "9", "platforms": escape}))
    async with talk(door) as guest:
        no_windows = await guest.get("/updates/OpenJarvis_latest_x64-setup.exe", headers=LOGIN)
        escaped = await guest.get("/updates/OpenJarvis_latest_amd64.AppImage", headers=LOGIN)
        no_android = await guest.get("/updates/HAI-OS_latest.apk", headers=LOGIN)

    assert (no_windows.status_code, escaped.status_code, no_android.status_code) == (404, 404, 404)
    assert b"outside the folder" not in escaped.content
