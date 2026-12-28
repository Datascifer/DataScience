from django.contrib.auth.views import LoginView, LogoutView
from django.urls import path

from ledger import views

urlpatterns = [
    path("login/", LoginView.as_view(template_name="login.html"), name="login"),
    path("logout/", LogoutView.as_view(), name="logout"),
    path("", views.report, name="report"),
    path("export/", views.export, name="export"),
    path("ready/", views.ready),
]
