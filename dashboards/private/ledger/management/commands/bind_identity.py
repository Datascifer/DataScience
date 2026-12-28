from getpass import getpass

from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from ledger.models import Identity


class Command(BaseCommand):
    help = "Create a passwordless reader from the configured issuer and a verified subject."

    def add_arguments(self, parser):
        parser.add_argument("username")
        parser.add_argument("--remove", action="store_true")

    @transaction.atomic
    def handle(self, username, remove, **options):
        if not settings.OIDC:
            raise CommandError("Requires configured production identity")
        if remove:
            count, _ = Identity.objects.filter(user__username=username).delete()
            if not count:
                raise CommandError("No identity found")
            return
        subject = getpass("Verified OIDC subject: ")
        if (
            not subject
            or len(subject) > 255
            or not subject.isascii()
            or not subject.isprintable()
        ):
            raise CommandError("Invalid subject")
        issuer = settings.OIDC["ISSUER"]
        if Identity.objects.filter(issuer=issuer, subject=subject).exists():
            raise CommandError("Already bound")
        users = get_user_model()
        if users.objects.filter(username=username).exists():
            raise CommandError("Use a new account name")
        user = users(username=username)
        user.set_unusable_password()
        user.full_clean()
        user.save()
        Identity.objects.create(user=user, issuer=issuer, subject=subject)
