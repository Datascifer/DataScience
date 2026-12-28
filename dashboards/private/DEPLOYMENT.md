# Production identity and HTTPS

**Upgrade from v1.3.0** · Production now requires a configured OpenID Connect provider and a provisioned reader. Existing password accounts cannot sign in to production. Rehearse a replacement binding and grants in staging before switching traffic. Keep local mode on loopback with synthetic data. Never use local mode as an outage fallback.

## Configure the application

Build the [image](Dockerfile) and follow the [deployment checklist](README.md#deployment-checklist). Supply settings at runtime. Do not store secrets in the repository, image or browser.

| Variable | Expected value |
|---|---|
| CURRENT_MODE | production (default) |
| CURRENT_HOST | Exact lowercase application DNS name, without scheme or port |
| DJANGO_SECRET_KEY | Stable random secret, at least 50 characters |
| OIDC_ISSUER | Exact issuer from the trusted provider discovery document |
| OIDC_AUTHORIZE_URL, OIDC_TOKEN_URL, OIDC_JWKS_URL | Exact HTTPS authorization, token and signing-key endpoints |
| OIDC_CLIENT_ID, OIDC_CLIENT_SECRET | Confidential web client using client_secret_basic |
| OIDC_MFA_ACR | A single case-sensitive authentication context guaranteed by that provider to require MFA |
| PGHOST, PGDATABASE, PGUSER | PostgreSQL DNS hostname, database and runtime role |
| PGSSLROOTCERT | Readable path to the PostgreSQL CA bundle |
| PG_AUTH | password with PGPASSWORD, or azure without PGPASSWORD |
| AZURE_CLIENT_ID | Optional user-assigned managed identity client ID, distinct from OIDC_CLIENT_ID |

Use standard HTTPS endpoints without custom ports, query strings or fragments. Register exactly `https://<CURRENT_HOST>/callback/` with a trailing slash. Enable the authorization code flow, query response mode, PKCE S256, openid scope and RS256 ID tokens. The provider must issue a single audience for this client. Confirm that it returns both acr and auth_time, including for existing SSO sessions.

The [login handler](current/identity.py) requests the configured context and checks the returned signed claim. Requesting an MFA context alone does not guarantee MFA. Do not guess the value or substitute a generic login level. If the provider cannot attest to MFA this way, this integration is incompatible. Authentication must be at most five minutes old at callback, with 30 seconds of future clock tolerance. Sessions last one hour. Logout ends the application session only. Factor enrollment, challenges, recovery and provider logout policy belong to the provider.

## Provision access

Run the commands inside the application environment after migrations. Use a verified issuer and the immutable subject for this specific client. Email is never an account key.

```sh
python manage.py bind_identity staff_001
python manage.py grant_site staff_001 Harbor
```

The first command prompts for the subject and creates a new account without a usable password. The second grants read access. Only grant --export when the account may download every assigned site. To revoke the binding run `python manage.py bind_identity staff_001 --remove`. The next authenticated request signs out. The local account and assignments remain for review. Use a new account name for a replacement identity.

## Database identity

The optional [Azure adapter](current/azure_pg/base.py) uses ManagedIdentityCredential on an Azure host with an assigned identity. Enable Microsoft Entra authentication for Azure Database for PostgreSQL and map the identity to the PGUSER role. Grant the runtime role only required schema usage, table operations and sequence privileges. Keep DDL on a separate migration role.

With PG_AUTH=azure omit PGPASSWORD entirely. Each new physical connection requests a token from the SDK for the public Azure PostgreSQL scope. The SDK can reuse a valid cached token. There is no fallback to static credentials. The web OIDC client secret is still required. Both database modes use verify-full. Run tests against disposable databases only.

## HTTPS and rollout

1. Terminate TLS 1.2 or higher at a trusted ingress with a valid certificate. Redirect HTTP to the same HTTPS origin with 301 or 308. Block direct access to Gunicorn. Set TRUST_TLS_PROXY=1 only if the proxy overwrites X-Forwarded-Proto with the actual scheme. Preserve Host. Exclude callback query strings, cookies, tokens and authorization headers from logs. Do not cache authenticated pages.
2. Back up the database, apply migrations once and run `python manage.py check --deploy`. Review W005 and W021 before enabling HSTS for every subdomain or requesting preload. The default policy covers the application hostname for one hour.
3. From a runtime instance with access to the public origin, run `python manage.py validate_deployment`. It checks HTTP redirect, TLS trust and hostname, response headers, managed login, protected routes, readiness, issuer metadata, advertised S256 and RS256 support, RSA key availability, PostgreSQL TLS and migration state. It expects public discovery and signing keys and does not follow redirects. A failure stops validation.
4. Verify a real test account completes MFA. Confirm that a lower-assurance login fails, the approved site is visible, export is denied by default, revocation takes effect and logout ends access. Verify the configured database role and provider logs. A successful automated preflight cannot certify these tenant policies.
5. Promote only after reviewing results. If necessary, withdraw traffic and restore a compatible image and configuration. Review the previous version’s password login policy before rollback.

## Offline verification

In the [local development environment](README.md#local-sqlite-alternative) run `python manage.py test` and `python tls_smoke.py` from dashboards/private. The second command requires OpenSSL and uses a temporary certificate and loopback server. Tests use signed fixture tokens, simulated provider HTTP responses and mocked Azure credentials. They do not contact a tenant.

References include [OpenID Connect Core](https://openid.net/specs/openid-connect-core-1_0.html), [Authlib for Django](https://docs.authlib.org/en/latest/client/django.html), [Microsoft managed identity for databases](https://learn.microsoft.com/en-us/azure/app-service/tutorial-connect-msi-azure-database) and the [Django deployment checklist](https://docs.djangoproject.com/en/5.2/howto/deployment/checklist/).
