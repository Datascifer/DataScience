from django.contrib.auth import get_user_model
from django.contrib.auth.models import Permission
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from ledger.models import Site


class Command(BaseCommand):
    help = "Assign a site. Export permission applies to all assigned sites."

    def add_arguments(self, parser):
        parser.add_argument("username")
        parser.add_argument("site")
        flags = parser.add_mutually_exclusive_group()
        flags.add_argument("--export", action="store_true")
        flags.add_argument("--remove", action="store_true")
        flags.add_argument("--view-only", action="store_true")

    @transaction.atomic
    def handle(self, username, site, export, **options):
        account = (
            get_user_model().objects.filter(username=username, is_active=True).first()
        )
        location = Site.objects.filter(name=site).first()
        if not account or not location:
            raise CommandError("Unknown site or inactive/missing user")
        if options["remove"]:
            location.readers.remove(account)
        else:
            location.readers.add(account)
        permission = Permission.objects.get(
            content_type__app_label="ledger", codename="export_reading"
        )
        if export:
            account.user_permissions.add(permission)
        elif options["view_only"] or not account.solar_sites.exists():
            account.user_permissions.remove(permission)
