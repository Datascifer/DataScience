# Current · Private solar dashboard

**v1.4.0 production change** · Read the [managed identity and MFA guide](DEPLOYMENT.md) before upgrading. Local accounts and password login below are for local testing.

Use this Django application when the server must restrict which sites a reader can see. It shares the public examples’ CSV schema. It has its own database, access checks and deployment. Never put confidential data in the sibling web bundle or in Git.

![Authenticated site report with synthetic data](../previews/private.png)

## Local Docker Compose

Run from dashboards/private with Docker Compose v2 and Python 3.12. These commands create a local PostgreSQL 16 volume, migrate it and start Gunicorn on the loopback interface.

```sh
python local_env.py
docker compose up --build -d --wait web
docker compose exec web python manage.py import_solar
docker compose exec web python manage.py create_reader analyst
docker compose exec web python manage.py grant_site analyst Harbor
```

Open http://127.0.0.1:8013/ and sign in with the password you chose. Select seven days to check Harbor’s 15,021 kWh. The screenshot shows an account with all four sites. The Compose database owner is intended only for this isolated local example.

- Run `docker compose down` to stop without deleting data. Keep .env with the volume. The setup helper refuses to overwrite it. A fresh key invalidates sessions and changing the local password file does not rotate PostgreSQL credentials.
- View logs with `docker compose logs web migrate`. Readiness at /ready/ queries the readings table and returns HTTP 503 if unavailable.
- Use `docker compose exec web python manage.py test` for the PostgreSQL tests. The test runner creates a separate test database.

## Local SQLite alternative

Use a clean Python 3.12 virtual environment. In a POSIX shell from dashboards/private run the following.

```sh
python -m pip install -r requirements.txt
export CURRENT_MODE=local
export DJANGO_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(56))')"
python manage.py migrate
python manage.py collectstatic --noinput
python manage.py import_solar
python manage.py create_reader analyst
python manage.py grant_site analyst Harbor
python manage.py test
python manage.py runserver 127.0.0.1:8013
```

Keep the signing key stable for the session. SQLite is selected only in local mode without PGHOST. The two quickstarts use independent databases.

## Accounts and data

Prefix the following commands with `docker compose exec web` for Docker.

| Task | Command |
|---|---|
| Create an account with no assigned sites | `python manage.py create_reader analyst` |
| Add a site | `python manage.py grant_site analyst Summit` |
| Allow download of all assigned sites | `python manage.py grant_site analyst Harbor --export` |
| Assign Harbor and remove direct export permission | `python manage.py grant_site analyst Harbor --view-only` |
| Remove Summit access | `python manage.py grant_site analyst Summit --remove` |
| Reset a password interactively | `python manage.py changepassword analyst` |

The export permission applies across the account. Removing the last site also drops the direct permission. Keep reader accounts out of privileged groups. Both routes query current assignments on every request. Five failed attempts trigger a 15-minute lockout for that username and client IP pair. Sessions expire after an hour. Login and logout use CSRF-protected forms.

The [importer](ledger/management/commands/import_solar.py) upserts by site and day within one transaction. Invalid or duplicate records roll back the batch. Missing rows do not delete earlier data. Dates are calendar days ending at the latest selected reading. Missing days are not estimated. Totals use integer kWh and integer cents at 18¢ on site and 7¢ exported.

## Deployment checklist

1. Build with `docker build -t current:1.4.0 .`. Use the [Dockerfile](Dockerfile) independently of the local Compose settings. The image excludes the sample CSV and local credentials.
2. Supply a stable random DJANGO_SECRET_KEY, CURRENT_HOST (one bare hostname), PGHOST, PGDATABASE, PGUSER, the OIDC and database settings in the [production guide](DEPLOYMENT.md) and optionally PGPORT. Use a secret manager. The default production profile requires PostgreSQL with verify-full. Set PGSSLROOTCERT to a mounted, readable CA certificate path and use the server certificate’s DNS name.
3. Back up the database. Run `python manage.py migrate --noinput` once as a migration job before starting workers. Use a non-owner runtime role with only the necessary schema, table and sequence permissions. For data loading, mount a trusted CSV read-only and run `python manage.py import_solar /path/to/file.csv`.
4. Terminate HTTPS at a trusted ingress. Only set TRUST_TLS_PROXY=1 when it overwrites X-Forwarded-Proto and direct access to the app is blocked. Forward the approved Host header. Probe /ready/ through HTTPS. Do not cache authenticated responses.
5. Run `python manage.py check --deploy` with real settings. HSTS starts at one hour. Subdomain coverage and preload remain off pending domain-wide review (W005 and W021). Run `python production_check.py` for isolated settings assertions using temporary values. This does not connect to a production database.
6. Test sign-in, revocation and export on staging. Schedule `python manage.py clearsessions`, review log retention and rehearse backup restoration. Run `python manage.py validate_deployment` and verify a real MFA challenge before switching traffic. Roll back to a prior image only after confirming schema compatibility.

References include the [Django deployment checklist](https://docs.djangoproject.com/en/5.2/howto/deployment/checklist/), [Axes configuration](https://django-axes.readthedocs.io/en/latest/4_configuration.html), [PostgreSQL TLS modes](https://www.postgresql.org/docs/16/libpq-ssl.html) and [Compose startup order](https://docs.docker.com/compose/how-tos/startup-order/).
