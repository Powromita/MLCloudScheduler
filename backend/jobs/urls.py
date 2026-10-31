from django.urls import path

from .views import JobDetailView, JobListView

urlpatterns = [
    path("", JobListView.as_view(), name="jobs-list"),
    path("<int:pk>/", JobDetailView.as_view(), name="jobs-detail"),
]
