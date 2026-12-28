# DataScience v1.4.0

**Breaking change for the private dashboard.** Production requires OpenID Connect and a verified provider MFA context. Provision a new identity binding and site grants before upgrading. Local Compose keeps password login for synthetic examples.

[Production configuration and rollout](https://github.com/Datascifer/DataScience/blob/v1.4.0/dashboards/private/DEPLOYMENT.md) · [Architecture](https://github.com/Datascifer/DataScience/blob/v1.4.0/docs/architecture.md)

- Adds managed sign-in with PKCE, signed ID token checks, fresh MFA evidence and session revocation.
- Supports an optional Azure managed identity for PostgreSQL connections.
- Adds host-only secure cookies, browser security headers, a loopback TLS test and a read-only deployment validator.
- Covers SQLite and PostgreSQL with simulated identity-provider responses and Azure credentials. Live tenant, public ingress and cloud database validation are deployment steps.

Use DataScience-1.4.0.zip for the private app. The separate dashboard-static.zip includes public synthetic examples only. Verify both with SHA256SUMS.
