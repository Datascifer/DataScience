"""Create local-only secrets once. Never overwrite keys for an existing stack."""

import os
import secrets

if __name__ == "__main__":
    fd = os.open(".env", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        for key in ("DJANGO_SECRET_KEY", "PGPASSWORD"):
            print(f"{key}={secrets.token_urlsafe(56)}", file=f)
