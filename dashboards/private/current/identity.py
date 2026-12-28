"""Production sign-in uses a single trusted OpenID Connect provider."""

import time
from urllib.parse import urlsplit

from authlib.common.errors import AuthlibBaseError
from authlib.integrations.django_client import OAuth
from authlib.oidc.core import UserInfo
from django.conf import settings
from django.contrib.auth import login, logout
from django.contrib.auth.views import LoginView
from django.core.exceptions import PermissionDenied
from django.http import Http404
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_http_methods
from joserfc.errors import JoseError
from requests import RequestException

from ledger.models import Identity


class Headers:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        response = self.get_response(request)
        origin = (
            " https://" + urlsplit(settings.OIDC["AUTHORIZE_URL"]).netloc
            if settings.OIDC
            else ""
        )
        response["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'self'; img-src 'self'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'" + origin
        )
        response["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response["Referrer-Policy"] = "no-referrer"
        return response


class ManagedSession:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        config = settings.OIDC
        if config and request.user.is_authenticated:
            proof = request.session.get("managed", {})
            if (
                proof.get("acr") != config["MFA_ACR"]
                or proof.get("client") != config["CLIENT_ID"]
                or not Identity.objects.filter(
                    pk=proof.get("binding"), user=request.user, issuer=config["ISSUER"]
                ).exists()
            ):
                logout(request)
        return self.get_response(request)


def client(config):
    return OAuth().register(
        name="current",
        client_id=config["CLIENT_ID"],
        client_secret=config["CLIENT_SECRET"],
        issuer=config["ISSUER"],
        authorize_url=config["AUTHORIZE_URL"],
        access_token_url=config["TOKEN_URL"],
        jwks_uri=config["JWKS_URL"],
        id_token_signing_alg_values_supported=["RS256"],
        client_kwargs={
            "scope": "openid",
            "code_challenge_method": "S256",
            "default_timeout": 8,
        },
    )


@never_cache
@require_http_methods(["GET", "POST"])
def sign_in(request):
    config = settings.OIDC
    if not config:
        return LoginView.as_view(template_name="login.html")(request)
    if request.method == "GET":
        return render(request, "login.html", {"managed": True})
    return client(config).authorize_redirect(
        request,
        "https://" + settings.ALLOWED_HOSTS[0] + "/callback/",
        acr_values=config["MFA_ACR"],
        max_age=300,
        response_mode="query",
    )


@never_cache
@require_GET
def callback(request):
    config = settings.OIDC
    if not config:
        raise Http404
    if (
        not request.GET.get("state")
        or not request.GET.get("code")
        or request.GET.get("iss", config["ISSUER"]) != config["ISSUER"]
    ):
        raise PermissionDenied
    try:
        token = client(config).authorize_access_token(request, leeway=30)
    except (
        AuthlibBaseError,
        JoseError,
        RequestException,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        raise PermissionDenied from exc
    claims = token.get("userinfo")
    if not token.get("id_token") or not isinstance(claims, UserInfo):
        raise PermissionDenied
    now = time.time()
    when = claims.get("auth_time")
    if (
        claims.get("iss") != config["ISSUER"]
        or not isinstance(claims.get("sub"), str)
        or not claims.get("sub")
        or claims.get("acr") != config["MFA_ACR"]
        or not isinstance(when, int)
        or not -30 <= now - when <= 300
        or claims.get("aud") not in (config["CLIENT_ID"], [config["CLIENT_ID"]])
        or claims.get("azp", config["CLIENT_ID"]) != config["CLIENT_ID"]
    ):
        raise PermissionDenied
    binding = (
        Identity.objects.select_related("user")
        .filter(issuer=claims["iss"], subject=claims["sub"], user__is_active=True)
        .first()
    )
    if not binding:
        raise PermissionDenied
    login(request, binding.user, backend="django.contrib.auth.backends.ModelBackend")
    request.session["managed"] = {
        "binding": binding.pk,
        "acr": claims["acr"],
        "client": config["CLIENT_ID"],
    }
    return redirect("report")
