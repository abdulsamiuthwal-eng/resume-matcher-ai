"""Week 3 FastAPI microservice package."""

from matcher.api.main import HealthResponse, MatchRequest, MatchResponse, app

__all__ = ["HealthResponse", "MatchRequest", "MatchResponse", "app"]
