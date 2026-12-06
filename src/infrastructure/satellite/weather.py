"""Historical precipitation context for a field conversation."""
import math
from datetime import date

import httpx

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
SOURCE = "https://open-meteo.com/en/docs/historical-weather-api"


def historical_precipitation(latitude, longitude, start, end):
    """Return a gridded regional estimate only for a complete UTC date range."""
    with httpx.Client(timeout=6) as client:
        response = client.get(ARCHIVE, params={
            "latitude": round(latitude, 2), "longitude": round(longitude, 2),
            "start_date": start, "end_date": end, "daily": "precipitation_sum",
            "timezone": "GMT",
        })
        response.raise_for_status()
        daily = response.json()["daily"]
    values = daily["precipitation_sum"]
    expected = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    days = daily["time"]
    if len(values) != expected or len(days) != expected or days[0] != start or days[-1] != end:
        return None
    if any(value is None or not math.isfinite(value) or value < 0 for value in values):
        return None
    return {"start": start, "end": end, "precipitation_mm": round(sum(values), 1),
            "source": "Open-Meteo historical reanalysis", "source_url": SOURCE}
