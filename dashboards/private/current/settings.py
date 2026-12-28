"""Local HTTP requires explicit opt-in. Production expects HTTPS and PostgreSQL."""

from datetime import timedelta
from os import environ as env
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured

from .policy import hostname, provider

BASE_DIR = Path(__file__).resolve().parent.parent
MODE = env.get("CURRENT_MODE", "production")
if MODE not in {"local", "production"}:
    raise ImproperlyConfigured("Choose local or production")
PRODUCTION = MODE == "production"
SECRET_KEY = env.get("DJANGO_SECRET_KEY", "")
if len(SECRET_KEY) < 50 or len(set(SECRET_KEY)) < 12:
    raise ImproperlyConfigured(
        "Supply a random DJANGO_SECRET_KEY of at least 50 characters"
    )
DEBUG = False
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]"]
OIDC = provider(env) if PRODUCTION else None
if PRODUCTION:
    ALLOWED_HOSTS = [hostname(env.get("CURRENT_HOST", ""))]
    SESSION_COOKIE_NAME = "__Host-current"
    CSRF_COOKIE_NAME = "__Host-csrftoken"
    SECURE_SSL_REDIRECT = True
    SECURE_HSTS_SECONDS = 3600
    if env.get("TRUST_TLS_PROXY") == "1":
        SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

SESSION_COOKIE_SECURE = CSRF_COOKIE_SECURE = PRODUCTION
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
SESSION_COOKIE_AGE = 3600
SECURE_REFERRER_POLICY = "same-origin"
LOGIN_URL = "/login/"
LOGIN_REDIRECT_URL = "/"
LOGOUT_REDIRECT_URL = LOGIN_URL

PG_AUTH = env.get("PG_AUTH", "password")
if PG_AUTH not in ("password", "azure") or (
    PG_AUTH == "azure" and (not PRODUCTION or env.get("PGPASSWORD"))
):
    raise ImproperlyConfigured("Azure requires production mode without PGPASSWORD")
if PRODUCTION:
    hostname(env.get("PGHOST", ""))
if PRODUCTION or env.get("PGHOST"):
    DATABASES = {
        "default": {
            "ENGINE": "current.azure_pg"
            if PG_AUTH == "azure"
            else "django.db.backends.postgresql",
            "HOST": env["PGHOST"],
            "PORT": env.get("PGPORT", "5432"),
            "NAME": env["PGDATABASE"],
            "USER": env["PGUSER"],
            "PASSWORD": "" if PG_AUTH == "azure" else env["PGPASSWORD"],
            "OPTIONS": {
                "connect_timeout": 5,
                "sslmode": "verify-full" if PRODUCTION else "prefer",
            },
            "CONN_MAX_AGE": 60,
            "CONN_HEALTH_CHECKS": True,
        }
    }
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / "current.sqlite3",
        }
    }

INSTALLED_APPS = [
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.staticfiles",
    "axes",
    "ledger",
]
MIDDLEWARE = [
    "current.identity.Headers",
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "current.identity.ManagedSession",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "axes.middleware.AxesMiddleware",
]
AUTHENTICATION_BACKENDS = [
    "axes.backends.AxesStandaloneBackend",
    "django.contrib.auth.backends.ModelBackend",
]
AXES_FAILURE_LIMIT = 5
AXES_COOLOFF_TIME = timedelta(minutes=15)
AXES_LOCKOUT_PARAMETERS = [["username", "ip_address"]]
AXES_RESET_ON_SUCCESS = True
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation." + name + "Validator"}
    for name in ("UserAttributeSimilarity", "CommonPassword", "NumericPassword")
] + [
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
        "OPTIONS": {"min_length": 14},
    }
]
ROOT_URLCONF = "current.urls"
TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": ["django.contrib.auth.context_processors.auth"]
        },
    }
]
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
TIME_ZONE = "UTC"
USE_TZ = True
