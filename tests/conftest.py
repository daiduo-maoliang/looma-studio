"""Desktop and HTTP tests must not inherit a developer's provider profile."""
import ipaddress
import socket

import pytest


@pytest.fixture(autouse=True)
def isolated_user_profile(tmp_path, monkeypatch):
    for var in ("APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "USERPROFILE", "HOME", "CODEX_HOME"):
        home = tmp_path / "test-profile" / var
        home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(var, str(home))
    for var in ("LOOMA_SDXL_PYTHON", "XIYUAN_SDXL_PYTHON"):
        monkeypatch.delenv(var, raising=False)

    # Real local Web Studio is exercised over TCP. Cloud transports must be
    # doubled by the test; fail closed even if a mocked method gets renamed.
    connect, resolve = socket.socket.connect, socket.getaddrinfo

    def local(host):
        if isinstance(host, bytes):
            host = host.decode("ascii")
        if host is None or host == "localhost":
            return
        try:
            if ipaddress.ip_address(host).is_loopback:
                return
        except ValueError:
            pass
        pytest.fail("Tests must mock external HTTP; only loopback is allowed")

    def guarded_connect(sock, address):
        if isinstance(address, tuple):
            local(address[0])
        return connect(sock, address)

    def guarded_resolve(host, *args, **kwargs):
        local(host)
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_resolve)
