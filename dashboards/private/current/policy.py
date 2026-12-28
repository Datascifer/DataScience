"""Deployment settings are explicit. Provider URLs come from the operator only."""

import re
from urllib.parse import urlsplit

from django.core.exceptions import ImproperlyConfigured


def hostname(value):
    if (
        len(value) > 253
        or len(value.split(".")) < 2
        or not all(
            re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", part)
            for part in value.split(".")
        )
    ):
        raise ImproperlyConfigured("Use a single lower-case DNS name")
    return value


def provider(env):
    keys = (
        "ISSUER",
        "AUTHORIZE_URL",
        "TOKEN_URL",
        "JWKS_URL",
        "CLIENT_ID",
        "CLIENT_SECRET",
        "MFA_ACR",
    )
    values = {k: env.get("OIDC_" + k, "") for k in keys}
    for k, v in values.items():
        if not v or (k == "ISSUER" and len(v) > 512) or any(c.isspace() for c in v):
            raise ImproperlyConfigured("Set OIDC_" + k)
        if k.endswith("_URL") or k == "ISSUER":
            url = urlsplit(v)
            if (
                url.scheme != "https"
                or url.netloc != url.hostname
                or url.query
                or url.fragment
            ):
                raise ImproperlyConfigured(
                    "Use HTTPS provider URLs without credentials, ports, queries or fragments"
                )
            hostname(url.hostname)
    return values
