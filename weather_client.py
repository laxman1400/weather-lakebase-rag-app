"""National Weather Service (NWS) client for weather-document ingestion.

The homework API accepts user-friendly locations such as ``"Chicago, IL"`` as
well as latitude/longitude pairs. The NWS ``/points`` endpoint itself requires
coordinates, so city/state strings are geocoded first. The actual weather
content (forecasts and alerts) always comes from api.weather.gov.
"""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_NWS_BASE_URL = os.environ.get("NWS_API_BASE_URL", "https://api.weather.gov").rstrip("/")
_GEOCODER_BASE_URL = os.environ.get(
    "WEATHER_GEOCODER_BASE_URL", "https://nominatim.openstreetmap.org"
).rstrip("/")
_USER_AGENT = os.environ.get(
    "NWS_USER_AGENT",
    "databricks-weather-rag/1.0 (educational project)",
)
_DEFAULT_TIMEOUT = 30
_COORD_RE = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*[,/]\s*(-?\d+(?:\.\d+)?)\s*$"
)


class WeatherClient:
    """Small NWS API wrapper with normalization helpers for RAG documents."""

    def __init__(self, timeout: int = _DEFAULT_TIMEOUT):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": _USER_AGENT,
                "Accept": "application/geo+json, application/json",
            }
        )
        retry = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
        )
        self._session.mount("https://", HTTPAdapter(max_retries=retry))

    def _get_json(self, url_or_path: str, params: dict[str, Any] | None = None) -> dict:
        url = (
            url_or_path
            if url_or_path.startswith("http://") or url_or_path.startswith("https://")
            else f"{_NWS_BASE_URL}{url_or_path}"
        )
        response = self._session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _validate_coordinates(lat: float, lon: float) -> tuple[float, float]:
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"Invalid coordinates: {lat}, {lon}")
        return lat, lon

    def resolve_location(self, location: str | dict[str, Any] | list | tuple) -> dict[str, Any]:
        """Resolve location input to lat/lon plus a human-readable label.

        Accepted forms:
        - ``"Chicago, IL"``
        - ``"41.8781,-87.6298"``
        - ``{"lat": 41.8781, "lon": -87.6298, "name": "Chicago, IL"}``
        - ``[41.8781, -87.6298]`` or ``(41.8781, -87.6298)``
        """
        if isinstance(location, dict):
            lat = location.get("lat", location.get("latitude"))
            lon = location.get("lon", location.get("lng", location.get("longitude")))
            if lat is None or lon is None:
                raise ValueError("Coordinate object must include lat/lon")
            lat, lon = self._validate_coordinates(float(lat), float(lon))
            label = str(location.get("name") or f"{lat:.4f},{lon:.4f}")
            return {"label": label, "lat": lat, "lon": lon}

        if isinstance(location, (list, tuple)) and len(location) == 2:
            lat, lon = self._validate_coordinates(float(location[0]), float(location[1]))
            return {"label": f"{lat:.4f},{lon:.4f}", "lat": lat, "lon": lon}

        if not isinstance(location, str) or not location.strip():
            raise ValueError("Location must be a city/state string or lat/lon pair")

        text = location.strip()
        match = _COORD_RE.match(text)
        if match:
            lat, lon = self._validate_coordinates(float(match.group(1)), float(match.group(2)))
            return {"label": text, "lat": lat, "lon": lon}

        # api.weather.gov does not geocode city/state strings. Use Nominatim only
        # for coordinate resolution; all weather documents still come from NWS.
        response = self._session.get(
            f"{_GEOCODER_BASE_URL}/search",
            params={"q": text, "format": "jsonv2", "limit": 1, "countrycodes": "us"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        results = response.json()
        if not results:
            raise ValueError(f"Could not resolve location: {text}")

        lat, lon = self._validate_coordinates(float(results[0]["lat"]), float(results[0]["lon"]))
        return {"label": text, "lat": lat, "lon": lon}

    def get_point_metadata(self, lat: float, lon: float) -> dict[str, Any]:
        return self._get_json(f"/points/{lat:.4f},{lon:.4f}")

    def get_forecast(self, forecast_url: str) -> dict[str, Any]:
        return self._get_json(forecast_url)

    def get_active_alerts(self, lat: float, lon: float) -> dict[str, Any]:
        # Point-filtered alerts are more relevant than pulling every alert for
        # the entire state and then trying to infer geographic applicability.
        return self._get_json("/alerts/active", params={"point": f"{lat:.4f},{lon:.4f}"})

    @staticmethod
    def _forecast_id(lat: float, lon: float, period: dict[str, Any]) -> str:
        stable_key = "|".join(
            [
                f"{lat:.4f}",
                f"{lon:.4f}",
                str(period.get("startTime") or ""),
                str(period.get("name") or period.get("number") or ""),
            ]
        )
        return "forecast:" + hashlib.sha256(stable_key.encode("utf-8")).hexdigest()

    @staticmethod
    def _alert_text(properties: dict[str, Any]) -> str:
        parts = []
        description = (properties.get("description") or "").strip()
        instruction = (properties.get("instruction") or "").strip()
        if description:
            parts.append(description)
        if instruction:
            parts.append("Instructions: " + instruction)
        return "\n\n".join(parts).strip()

    def fetch_documents_for_location(
        self,
        location: str | dict[str, Any] | list | tuple,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Fetch and normalize active alerts plus narrative forecast periods."""
        resolved = self.resolve_location(location)
        label = resolved["label"]
        lat = resolved["lat"]
        lon = resolved["lon"]
        limit = max(1, min(int(limit), 100))

        point = self.get_point_metadata(lat, lon)
        point_props = point.get("properties") or {}
        forecast_url = point_props.get("forecast")
        if not forecast_url:
            raise ValueError(f"NWS did not return a forecast endpoint for {label}")

        documents: list[dict[str, Any]] = []
        synced_at = datetime.now(timezone.utc).isoformat()

        # Alerts first so a small user-supplied limit does not accidentally drop
        # the most urgent weather narratives behind forecast-period rows.
        alerts = self.get_active_alerts(lat, lon)
        for feature in alerts.get("features", []) or []:
            props = feature.get("properties") or {}
            narrative = self._alert_text(props)
            if not narrative:
                continue
            alert_id = feature.get("id") or props.get("id")
            if not alert_id:
                raw_key = "|".join(
                    [
                        f"{lat:.4f}",
                        f"{lon:.4f}",
                        str(props.get("event") or "alert"),
                        str(props.get("sent") or props.get("effective") or ""),
                    ]
                )
                alert_id = "alert:" + hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

            documents.append(
                {
                    "id": str(alert_id),
                    "location": label,
                    "source_type": "alert",
                    "headline": props.get("event") or props.get("headline") or "Weather Alert",
                    "narrative_text": narrative,
                    "issued_at": props.get("sent") or props.get("onset"),
                    "effective_at": props.get("effective") or props.get("onset"),
                    "payload": feature,
                    "synced_at": synced_at,
                }
            )

        forecast = self.get_forecast(forecast_url)
        forecast_props = forecast.get("properties") or {}
        forecast_updated = forecast_props.get("updated") or forecast_props.get("generatedAt")
        for period in forecast_props.get("periods", []) or []:
            narrative = (period.get("detailedForecast") or "").strip()
            if not narrative:
                continue
            documents.append(
                {
                    "id": self._forecast_id(lat, lon, period),
                    "location": label,
                    "source_type": "forecast",
                    "headline": period.get("name") or "Forecast",
                    "narrative_text": narrative,
                    "issued_at": forecast_updated,
                    "effective_at": period.get("startTime"),
                    "payload": period,
                    "synced_at": synced_at,
                }
            )

        return documents[:limit]
