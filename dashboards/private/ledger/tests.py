from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import OperationalError
from django.test import Client, TestCase

from .models import Reading, Site


class AccessTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.reader = get_user_model().objects.create_user(
            "reader", password="Test-only phrase 314!"
        )
        cls.site = Site.objects.create(name="Harbor")
        cls.site.readers.add(cls.reader)
        for site in (cls.site, Site.objects.create(name="Summit")):
            for day in (1, 15):
                Reading.objects.create(
                    site=site, day=date(2026, 1, day), consumed=3, exported=2
                )

    def test_anonymous(self):
        for url in ("/", "/export/"):
            self.assertRedirects(self.client.get(url), f"/login/?next={url}")

    def test_membership(self):
        self.client.force_login(self.reader)
        result = self.client.get("/")
        self.assertContains(result, "Harbor")
        self.assertNotContains(result, "Summit")
        self.assertEqual(result.context["energy"], 10)
        self.assertIn("no-store", result["Cache-Control"])
        self.assertEqual(self.client.get("/?site=Summit").status_code, 404)
        self.assertEqual(self.client.get("/?days=-5").status_code, 404)
        self.assertEqual(self.client.get("/export/").status_code, 403)
        self.site.readers.clear()
        self.assertEqual(self.client.get("/").status_code, 403)

    def test_export_boundaries(self):
        call_command("grant_site", "reader", "Harbor", export=True)
        self.client.force_login(self.reader)
        response = self.client.get("/export/?days=7")
        self.assertContains(response, "2026-01-15,Harbor,5,3,2,68")
        self.assertNotContains(response, "2026-01-01")
        self.assertNotContains(response, "Summit")
        self.assertEqual(self.client.get("/export/?site=Summit").status_code, 404)
        self.site.readers.clear()
        self.assertEqual(self.client.get("/export/").status_code, 403)

    def test_revoke(self):
        self.client.force_login(self.reader)
        call_command("grant_site", "reader", "Harbor", export=True)
        self.assertEqual(self.client.get("/export/").status_code, 200)
        call_command("grant_site", "reader", "Harbor", view_only=True)
        self.assertEqual(self.client.get("/export/").status_code, 403)
        call_command("grant_site", "reader", "Harbor", remove=True)
        self.assertEqual(self.client.get("/").status_code, 403)

    def test_csrf_and_logout(self):
        client = Client(enforce_csrf_checks=True)
        data = {"username": "reader", "password": "Test-only phrase 314!"}
        self.assertEqual(client.post("/login/", data).status_code, 403)
        client.get("/login/")
        data["csrfmiddlewaretoken"] = client.cookies["csrftoken"].value
        self.assertRedirects(client.post("/login/", data), "/")
        self.assertTrue(client.cookies["sessionid"]["httponly"])
        self.assertEqual(client.get("/logout/").status_code, 405)
        self.assertEqual(client.post("/logout/").status_code, 403)
        self.assertRedirects(
            client.post(
                "/logout/", {"csrfmiddlewaretoken": client.cookies["csrftoken"].value}
            ),
            "/login/",
        )
        self.assertEqual(client.get("/").status_code, 302)

    def test_throttle(self):
        for _ in range(5):
            response = self.client.post(
                "/login/", {"username": "reader", "password": "wrong"}
            )
        self.assertEqual(response.status_code, 429)

    def test_readiness(self):
        self.assertEqual(self.client.get("/ready/").status_code, 200)
        with patch.object(
            Reading.objects, "exists", side_effect=OperationalError("internal")
        ):
            self.assertEqual(self.client.get("/ready/").status_code, 503)

    def test_invalid_import_rolls_back(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.csv"
            path.write_text(
                "date,site,generation,consumed,exported,cents\n2026-01-02,Meadow,5,3,2,68\n2026-01-03,Meadow,8,3,2,68\n"
            )
            with self.assertRaises(CommandError):
                call_command("import_solar", str(path))
        self.assertFalse(Site.objects.filter(name="Meadow").exists())

    def test_weak_password(self):
        with (
            patch(
                "ledger.management.commands.create_reader.getpass", return_value="short"
            ),
            self.assertRaises(CommandError),
        ):
            call_command("create_reader", "trial")


class FixtureTests(TestCase):
    def test_repeatable_import(self):
        for _ in range(2):
            call_command("import_solar", stdout=StringIO())
        self.assertEqual(Reading.objects.count(), 720)
        user = get_user_model().objects.create_user("analyst")
        user.solar_sites.set(Site.objects.all())
        self.client.force_login(user)
        self.assertContains(self.client.get("/"), "171,339")
        self.assertContains(self.client.get("/?site=Harbor&days=7"), "15,021")
