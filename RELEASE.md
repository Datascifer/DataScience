# DataScience v1.3.0

[Private dashboard quickstart](https://github.com/Datascifer/DataScience/blob/v1.3.0/dashboards/private/README.md) · [Architecture](https://github.com/Datascifer/DataScience/blob/v1.3.0/docs/architecture.md)

- Adds a Django report with session login, password validation, login throttling, site assignments and a separate CSV export permission.
- Includes SQLite and PostgreSQL configuration, schema migrations, an atomic import command, Gunicorn, a non-root image and a local Docker Compose stack.
- Tests access boundaries, revocation, CSRF, logout, financial totals, import rollback, readiness and container startup.

Use DataScience-1.3.0.zip for the private application. The separate dashboard-static.zip contains three public examples with embedded synthetic data. It has no login. Check both archives with `sha256sum -c SHA256SUMS`.

No account, credential, database contents or live deployment is included with the private app.
