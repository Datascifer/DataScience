import csv
import re
from datetime import date
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from ledger.models import Reading, Site


class Command(BaseCommand):
    help = "Validate and upsert the solar fixture in one transaction."

    def add_arguments(self, parser):
        parser.add_argument(
            "path", nargs="?", type=Path, default=settings.BASE_DIR.parent / "solar.csv"
        )

    @transaction.atomic
    def handle(self, path, **options):
        seen = set()
        sites = {}
        with path.open(newline="", encoding="utf8") as f:
            reader = csv.reader(f)
            if next(reader, None) != [
                "date",
                "site",
                "generation",
                "consumed",
                "exported",
                "cents",
            ]:
                raise CommandError("Unexpected columns")
            for line, row in enumerate(reader, 2):
                try:
                    raw, name, g, c, e, v = row
                    day = date.fromisoformat(raw)
                    generation, used, sold, cents = map(int, (g, c, e, v))
                except ValueError as exc:
                    raise CommandError(f"Invalid record at line {line}") from exc
                if (
                    not re.fullmatch(r"[A-Za-z][A-Za-z0-9 _-]{0,79}", name)
                    or (day, name) in seen
                    or min(used, sold) < 0
                    or max(used, sold) > 2147483647
                    or generation != used + sold
                    or cents != 18 * used + 7 * sold
                ):
                    raise CommandError(f"Invalid or duplicate reading at line {line}")
                seen.add((day, name))
                if name not in sites:
                    sites[name] = Site.objects.get_or_create(name=name)[0]
                Reading.objects.update_or_create(
                    site=sites[name],
                    day=day,
                    defaults={"consumed": used, "exported": sold},
                )
        if not seen:
            raise CommandError("No readings")
        self.stdout.write(f"Imported {len(seen)} readings")
