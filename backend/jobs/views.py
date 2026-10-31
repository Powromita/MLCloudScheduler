"""jobs/views.py — GET /api/jobs/, GET /api/jobs/<id>/"""

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import Job
from .runner import reap_stale
from .serializers import JobSerializer


class JobListView(APIView):
    def get(self, request):
        reap_stale()
        qs = Job.objects.all()
        for field in ("kind", "status"):
            value = request.query_params.get(field)
            if value:
                qs = qs.filter(**{field: value})
        return Response(JobSerializer(qs[:50], many=True).data)


class JobDetailView(APIView):
    def get(self, request, pk):
        reap_stale()
        job = Job.objects.filter(pk=pk).first()
        if job is None:
            return Response({"error": "Not found"}, status=status.HTTP_404_NOT_FOUND)
        return Response(JobSerializer(job).data)
