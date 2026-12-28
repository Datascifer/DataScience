import json
import time
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from django.contrib.auth import get_user_model
from django.core.exceptions import ImproperlyConfigured
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase, TestCase, override_settings
from joserfc import jwt
from joserfc.jwk import RSAKey
from requests import Response

from current.azure_pg.base import SCOPE, DatabaseWrapper, PostgreSQL
from current.policy import provider
from ledger.management.commands.validate_deployment import (
    validate_http,
    validate_provider,
)
from ledger.models import Site

CONFIG = {
    "ISSUER": "https://login.example.org",
    "CLIENT_ID": "current",
    "CLIENT_SECRET": "test-only",
    "AUTHORIZE_URL": "https://login.example.org/authorize",
    "TOKEN_URL": "https://login.example.org/token",
    "JWKS_URL": "https://login.example.org/keys",
    "MFA_ACR": "urn:example:mfa",
}


@override_settings(OIDC=CONFIG, ALLOWED_HOSTS=["testserver"])
class ManagedTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        with patch(
            "ledger.management.commands.bind_identity.getpass", return_value="staff-1"
        ):
            call_command("bind_identity", "staff")
        cls.user = get_user_model().objects.get(username="staff")
        Site.objects.create(name="Harbor").readers.add(cls.user)
        cls.key = RSAKey.generate_key(2048, parameters={"kid": "test"})

    def begin(self):
        res = self.client.post("/login/", secure=True)
        params = parse_qs(urlsplit(res.url).query)
        self.assertEqual(params["code_challenge_method"], ["S256"])
        self.assertEqual(params["acr_values"], [CONFIG["MFA_ACR"]])
        self.assertEqual(params["redirect_uri"], ["https://testserver/callback/"])
        self.assertEqual(params["max_age"], ["300"])
        return params["state"][0], params["nonce"][0]

    def complete(self, **changes):
        state, nonce = self.begin()
        now = int(time.time())
        claims = {
            "iss": CONFIG["ISSUER"],
            "sub": "staff-1",
            "aud": "current",
            "nonce": nonce,
            "acr": CONFIG["MFA_ACR"],
            "auth_time": now,
            "iat": now,
            "exp": now + 300,
        }
        claims.update(changes)
        token = jwt.encode({"alg": "RS256", "kid": "test"}, claims, self.key)

        def send(request, **kwargs):
            response = Response()
            response.status_code = 200
            response.headers["Content-Type"] = "application/json"
            if request.url == CONFIG["TOKEN_URL"]:
                self.assertIn("code_verifier=", request.body)
                self.assertTrue(request.headers["Authorization"].startswith("Basic "))
                payload = {
                    "id_token": token,
                    "access_token": "test-only",
                    "token_type": "Bearer",
                }
            else:
                self.assertEqual(request.url, CONFIG["JWKS_URL"])
                payload = {"keys": [self.key.as_dict(private=False)]}
            response._content = json.dumps(payload).encode()
            return response

        with patch("requests.Session.send", side_effect=send):
            return self.client.get(
                "/callback/", {"state": state, "code": "example"}, secure=True
            )

    def test_login_and_revocation(self):
        self.assertFalse(self.user.has_usable_password())
        self.assertNotContains(self.client.get("/login/"), 'name="password"')
        self.assertEqual(self.complete().status_code, 302)
        self.assertContains(self.client.get("/"), "Harbor")
        self.assertEqual(self.client.get("/export/").status_code, 403)
        call_command("bind_identity", "staff", remove=True)
        self.assertEqual(self.client.get("/").status_code, 302)

    def test_missing_or_weak_assurance(self):
        for changes in [
            {"acr": "basic"},
            {"acr": None},
            {"auth_time": 1},
            {"auth_time": None},
            {"auth_time": int(time.time()) + 3600},
        ]:
            with self.subTest(changes=changes):
                self.assertEqual(self.complete(**changes).status_code, 403)
                self.assertNotIn("_auth_user_id", self.client.session)

    def test_invalid_identity(self):
        for changes in [
            {"aud": "other"},
            {"iss": "https://other.example.org"},
            {"sub": "unknown"},
            {"nonce": "other"},
            {"exp": 1},
        ]:
            with self.subTest(changes=changes):
                self.assertEqual(self.complete(**changes).status_code, 403)

    def test_missing_state(self):
        self.assertEqual(
            self.client.get("/callback/?code=test&state=missing").status_code, 403
        )

    def test_unmanaged_session(self):
        self.client.force_login(self.user)
        self.assertEqual(self.client.get("/").status_code, 302)


class DeploymentTests(SimpleTestCase):
    def test_provider_urls(self):
        env = {"OIDC_" + k: v for k, v in CONFIG.items()}
        self.assertEqual(provider(env), CONFIG)
        for bad in [
            "http://example.org",
            "https://user@example.org",
            "https://example.org?x=1",
            "",
        ]:
            with self.assertRaises(ImproperlyConfigured):
                provider({**env, "OIDC_TOKEN_URL": bad})

    @patch.object(PostgreSQL, "get_new_connection")
    @patch("current.azure_pg.base.credential")
    def test_passwordless_connections(self, identity, connect):
        params = {"host": "db.example.org"}
        for value in ["first", "second"]:
            identity.return_value.get_token.return_value.token = value
            DatabaseWrapper({}).get_new_connection(params)
            identity.return_value.get_token.assert_called_with(SCOPE)
            connect.assert_called_with({**params, "password": value})
        self.assertNotIn("password", params)
        identity.return_value.get_token.side_effect = RuntimeError("offline")
        with self.assertRaises(RuntimeError):
            DatabaseWrapper({}).get_new_connection(params)
        self.assertEqual(connect.call_count, 2)


class PreflightTests(SimpleTestCase):
    def test_local_refused(self):
        with self.assertRaises(CommandError):
            call_command("validate_deployment")

    @patch("ledger.management.commands.validate_deployment.fetch")
    def test_https_and_redirects(self, fetch):
        origin = "https://solar.example.org"
        headers = {
            "Strict-Transport-Security": "max-age=3600",
            "Content-Security-Policy": "frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        }

        def responses():
            return [
                Mock(headers={"Location": origin + "/"}),
                Mock(headers=headers, text="Continue with organization MFA"),
                Mock(headers={"Location": "/login/?next=/"}),
                Mock(headers={"Location": "/login/?next=/export/"}),
                Mock(text="ready"),
            ]

        fetch.side_effect = responses()
        validate_http(origin)
        headers["Strict-Transport-Security"] = "max-age=0"
        fetch.side_effect = responses()
        with self.assertRaises(CommandError):
            validate_http(origin)

    @patch("ledger.management.commands.validate_deployment.fetch")
    def test_discovery(self, fetch):
        metadata = {
            "issuer": CONFIG["ISSUER"],
            "authorization_endpoint": CONFIG["AUTHORIZE_URL"],
            "token_endpoint": CONFIG["TOKEN_URL"],
            "jwks_uri": CONFIG["JWKS_URL"],
            "id_token_signing_alg_values_supported": ["RS256"],
            "code_challenge_methods_supported": ["S256"],
            "acr_values_supported": [CONFIG["MFA_ACR"]],
        }
        fetch.return_value.json.side_effect = [
            metadata,
            {"keys": [{"kty": "RSA", "use": "sig", "alg": "RS256"}]},
            dict(metadata, issuer="https://other.example.org"),
        ]
        validate_provider(CONFIG)
        with self.assertRaises(CommandError):
            validate_provider(CONFIG)
