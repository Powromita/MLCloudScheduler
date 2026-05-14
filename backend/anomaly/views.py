"""anomaly/views.py"""

from rest_framework.views import APIView
from rest_framework.response import Response

from .models import AnomalyLogEntry
from .serializers import AnomalyLogEntrySerializer


class AnomalyLogListView(APIView):
    """GET /api/anomaly/logs/ — list anomaly detection logs."""

    def get(self, request):
        qs = AnomalyLogEntry.objects.all()[:500]
        return Response(AnomalyLogEntrySerializer(qs, many=True).data)


class AnomalyLogSummaryView(APIView):
    """GET /api/anomaly/summary/ — aggregate anomaly statistics."""

    def get(self, request):
        total = AnomalyLogEntry.objects.count()
        anomalies = AnomalyLogEntry.objects.filter(is_anomaly=True).count()
        z_flags = AnomalyLogEntry.objects.filter(z_score_flag=True).count()
        iforest_flags = AnomalyLogEntry.objects.filter(iforest_flag=True).count()
        return Response({
            "total_checked": total,
            "total_anomalies": anomalies,
            "anomaly_rate": round(anomalies / max(total, 1) * 100, 2),
            "z_score_flags": z_flags,
            "iforest_flags": iforest_flags,
            "predictive_entries": AnomalyLogEntry.objects.filter(scheduler_type="predictive").count(),
            "reactive_entries": AnomalyLogEntry.objects.filter(scheduler_type="reactive").count(),
        })
