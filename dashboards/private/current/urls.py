from django.contrib.auth.views import LogoutView
from django.urls import path

from ledger import views

from .identity import callback, sign_in

urlpatterns = [
    path("login/", sign_in, name="login"),
    path("callback/", callback, name="callback"),
    path("logout/", LogoutView.as_view(), name="logout"),
    path("", views.report, name="report"),
    path("export/", views.export, name="export"),
    path("ready/", views.ready),
]
