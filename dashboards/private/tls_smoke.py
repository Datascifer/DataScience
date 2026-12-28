"""Exercise the production HTTPS middleware over an actual local TLS connection."""

import ssl
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from wsgiref.simple_server import make_server

from django.core.wsgi import get_wsgi_application
from urllib3 import HTTPSConnectionPool

import production_check  # noqa: F401  loads the synthetic production environment


def run():
    with (
        TemporaryDirectory() as temp,
        make_server("127.0.0.1", 0, get_wsgi_application()) as server,
    ):
        key, cert = [str(Path(temp) / name) for name in ("key.pem", "cert.pem")]
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=solar.example.org",
                "-addext",
                "subjectAltName=DNS:solar.example.org",
                "-keyout",
                key,
                "-out",
                cert,
            ],
            check=True,
            capture_output=True,
        )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert, key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        server.base_environ["HTTPS"] = "on"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with HTTPSConnectionPool(
                "127.0.0.1",
                port=server.server_port,
                server_hostname="solar.example.org",
                assert_hostname="solar.example.org",
                ca_certs=cert,
                cert_reqs="CERT_REQUIRED",
                timeout=5,
            ) as pool:
                for path, status in [("/login/", 200), ("/export/", 302)]:
                    res = pool.request(
                        "GET",
                        path,
                        headers={"Host": "solar.example.org"},
                        redirect=False,
                        retries=False,
                    )
                    assert res.status == status
                    assert "max-age=3600" in res.headers["Strict-Transport-Security"]
                    if path == "/login/":
                        assert "Secure" in res.headers["Set-Cookie"]
                        assert b"Continue with organization MFA" in res.data
        finally:
            server.shutdown()
            thread.join()
    print("Verified loopback TLS, secure cookies and anonymous export redirect.")


if __name__ == "__main__":
    run()
