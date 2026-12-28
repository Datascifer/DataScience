"""Acquire a database token when Django opens a physical connection."""

from functools import lru_cache
from os import environ

from azure.identity import ManagedIdentityCredential
from django.db.backends.postgresql.base import DatabaseWrapper as PostgreSQL

SCOPE = "https://ossrdbms-aad.database.windows.net/.default"


@lru_cache(maxsize=1)
def credential():
    client_id = environ.get("AZURE_CLIENT_ID")
    return (
        ManagedIdentityCredential(client_id=client_id)
        if client_id
        else ManagedIdentityCredential()
    )


class DatabaseWrapper(PostgreSQL):
    def get_new_connection(self, conn_params):
        token = credential().get_token(SCOPE)
        return super().get_new_connection({**conn_params, "password": token.token})
