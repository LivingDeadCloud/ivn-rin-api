import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    # "with" runs the app's lifespan, so the model is loaded at startup.
    # scope="session": one client (and one model load) for the whole test run.
    with TestClient(app) as test_client:
        yield test_client
    # Code after "yield" runs once, when all tests are finished (app shutdown)