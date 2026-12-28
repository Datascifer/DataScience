"""Run without a database connection using ephemeral, non-deployable settings."""

import os
import secrets

import django
from django.conf import settings
from django.core.checks import Tags, run_checks
from django.test import Client

os.environ.update(
    CURRENT_MODE="production",
    CURRENT_HOST="solar.example.org",
    DJANGO_SETTINGS_MODULE="current.settings",
    DJANGO_SECRET_KEY=secrets.token_urlsafe(56),
    OIDC_ISSUER="https://login.example.org",
    OIDC_CLIENT_ID="sample",
    OIDC_CLIENT_SECRET=secrets.token_urlsafe(),
    OIDC_MFA_ACR="urn:example:mfa",
    OIDC_AUTHORIZE_URL="https://login.example.org/authorize",
    OIDC_TOKEN_URL="https://login.example.org/token",
    OIDC_JWKS_URL="https://login.example.org/keys",
    PG_AUTH="password",
    TRUST_TLS_PROXY="0",
    PGHOST="db.example.org",
    PGUSER="reader",
    PGPASSWORD=secrets.token_urlsafe(),
    PGDATABASE="reports",
)
django.setup()
assert settings.DATABASES["default"]["OPTIONS"]["sslmode"] == "verify-full"
assert (
    not settings.DEBUG
    and settings.SESSION_COOKIE_SECURE
    and settings.CSRF_COOKIE_SECURE
)
client = Client(HTTP_HOST="solar.example.org")
assert client.get("/").status_code == 301
assert client.get("/", secure=True).status_code == 302
assert client.get("/", secure=True, HTTP_HOST="other.example.org").status_code == 400
assert client.get("/", HTTP_X_FORWARDED_PROTO="https").status_code == 301
response = client.get("/login/", secure=True)
assert response.status_code == 200 and b'name="password"' not in response.content
assert response.cookies["__Host-csrftoken"]["secure"]
assert "max-age=3600" in response["Strict-Transport-Security"]
assert "https://login.example.org" in response["Content-Security-Policy"]
# Domain-wide HSTS and preload require independent domain-owner review.
issues = run_checks(tags=[Tags.security], include_deployment_checks=True)
unexpected = [
    issue for issue in issues if issue.id not in {"security.W005", "security.W021"}
]
if unexpected:
    raise RuntimeError(unexpected)
print("Production settings passed. Domain-wide HSTS and preload remain opt-in.")
