from django.conf import settings
from django.db import models


class Site(models.Model):
    name = models.CharField(max_length=80, unique=True)
    readers = models.ManyToManyField(
        settings.AUTH_USER_MODEL, related_name="solar_sites"
    )


class Reading(models.Model):
    site = models.ForeignKey(Site, on_delete=models.PROTECT)
    day = models.DateField()
    consumed = models.PositiveIntegerField()
    exported = models.PositiveIntegerField()

    class Meta:
        constraints = (
            models.UniqueConstraint(fields=["site", "day"], name="one_site_day"),
        )
        permissions = (("export_reading", "Download authorized readings"),)
        ordering = ("day", "site__name")


class Identity(models.Model):
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    issuer = models.CharField(max_length=512)
    subject = models.CharField(max_length=255)

    class Meta:
        constraints = (
            models.UniqueConstraint(
                fields=["issuer", "subject"], name="one_provider_subject"
            ),
        )
