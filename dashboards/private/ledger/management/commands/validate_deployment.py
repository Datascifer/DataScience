"""Check the configured deployment. Never send a password or token in probes."""

from urllib.parse import urljoin

import requests
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connection
from django.db.migrations.executor import MigrationExecutor


def require(condition, message):
    if not condition:
        raise CommandError(message)


def fetch(url, status=(200,)):
    try:
        result = requests.get(url, timeout=8, allow_redirects=False)
    except requests.RequestException:
        raise CommandError("Deployment endpoint or certificate check failed") from None
    require(result.status_code in status, "Unexpected deployment endpoint status")
    return result


def validate_http(origin):
    redirect = fetch(origin.replace("https://", "http://", 1) + "/", (301, 308))
    require(
        redirect.headers.get("Location") == origin + "/",
        "Expected exact HTTPS redirect",
    )
    login = fetch(origin + "/login/")
    headers = login.headers
    hsts = headers.get("Strict-Transport-Security", "").lower().split(";")[0].strip()
    age = hsts.removeprefix("max-age=")
    require(
        hsts.startswith("max-age=") and age.isdigit() and int(age) >= 3600,
        "HSTS missing or too short",
    )
    require(
        "frame-ancestors 'none'" in headers.get("Content-Security-Policy", ""),
        "CSP missing",
    )
    require(headers.get("X-Content-Type-Options") == "nosniff", "Missing nosniff")
    require(headers.get("Referrer-Policy") == "no-referrer", "Referrer policy missing")
    require(
        "Continue with organization MFA" in login.text
        and 'name="password"' not in login.text,
        "Managed login unavailable",
    )
    for path in ["/", "/export/"]:
        redirect = fetch(origin + path, (302,))
        require(
            urljoin(origin, redirect.headers.get("Location", "")).split("?")[0]
            == origin + "/login/",
            "Expected sign-in redirect",
        )
    require(fetch(origin + "/ready/").text == "ready", "Readiness failed")


def validate_provider(config):
    metadata = fetch(
        config["ISSUER"].rstrip("/") + "/.well-known/openid-configuration"
    ).json()
    for field, key in [
        ("issuer", "ISSUER"),
        ("authorization_endpoint", "AUTHORIZE_URL"),
        ("token_endpoint", "TOKEN_URL"),
        ("jwks_uri", "JWKS_URL"),
    ]:
        require(metadata.get(field) == config[key], "Unexpected provider " + field)
    require(
        "RS256" in metadata.get("id_token_signing_alg_values_supported", []),
        "Provider must sign with RS256",
    )
    require(
        "S256" in metadata.get("code_challenge_methods_supported", []),
        "Provider must advertise PKCE S256",
    )
    require(
        config["MFA_ACR"] in metadata.get("acr_values_supported", [config["MFA_ACR"]]),
        "MFA context not advertised",
    )
    keys = fetch(config["JWKS_URL"]).json()["keys"]
    require(
        any(
            key.get("kty") == "RSA"
            and key.get("use", "sig") == "sig"
            and key.get("alg", "RS256") == "RS256"
            for key in keys
        ),
        "No RSA signing key",
    )


class Command(BaseCommand):
    help = "Read-only checks of the configured production origin, OIDC metadata and database."

    def handle(self, **options):
        require(settings.PRODUCTION, "Refusing to certify a local profile")
        validate_http("https://" + settings.ALLOWED_HOSTS[0])
        validate_provider(settings.OIDC)
        with connection.cursor() as cursor:
            cursor.execute("SELECT ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid()")
            require(cursor.fetchone() == (True,), "PostgreSQL TLS required")
        executor = MigrationExecutor(connection)
        require(
            not executor.migration_plan(executor.loader.graph.leaf_nodes()),
            "Unapplied migrations",
        )
        self.stdout.write(
            "Origin, discovery, signing keys, database TLS and migrations passed. Verify MFA with a real test account separately."
        )
