import csv
from datetime import timedelta
from decimal import Decimal

from django.contrib.auth.decorators import login_required, permission_required
from django.core.exceptions import PermissionDenied
from django.db import DatabaseError
from django.db.models import Max, Sum
from django.http import Http404, HttpResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET

from .models import Reading


def window(request):
    sites = request.user.solar_sites.order_by("name")
    if not sites.exists():
        raise PermissionDenied
    days = request.GET.get("days", "30")
    if days not in {"7", "30", "90"}:
        raise Http404
    selected = request.GET.get("site", "")
    records = Reading.objects.filter(site__in=sites)
    if selected:
        if not sites.filter(name=selected).exists():
            raise Http404
        records = records.filter(site__name=selected)
    end = records.aggregate(end=Max("day"))["end"]
    if end:
        records = records.filter(day__gte=end - timedelta(days=int(days) - 1))
    return records, {
        "sites": sites,
        "selected": selected,
        "days": days,
        "end": end,
        "periods": ["7", "30", "90"],
    }


@never_cache
@login_required
@require_GET
def report(request):
    records, context = window(request)
    totals = (
        records.values("site__name")
        .annotate(used=Sum("consumed"), sold=Sum("exported"))
        .order_by("site__name")
    )
    used = sum(r["used"] for r in totals)
    sold = sum(r["sold"] for r in totals)
    return render(
        request,
        "report.html",
        {
            **context,
            "totals": totals,
            "energy": used + sold,
            "value": Decimal(18 * used + 7 * sold) / 100,
            "sold": sold,
        },
    )


@never_cache
@login_required
@permission_required("ledger.export_reading", raise_exception=True)
@require_GET
def export(request):
    records, _ = window(request)
    response = HttpResponse(
        content_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="solar.csv"'},
    )
    out = csv.writer(response)
    out.writerow(["date", "site", "generation", "consumed", "exported", "cents"])
    for day, site, used, sold in records.values_list(
        "day", "site__name", "consumed", "exported"
    ):
        out.writerow([day, site, used + sold, used, sold, 18 * used + 7 * sold])
    return response


@never_cache
@require_GET
def ready(request):
    try:
        Reading.objects.exists()
    except DatabaseError:
        return HttpResponse(status=503)
    return HttpResponse("ready")
