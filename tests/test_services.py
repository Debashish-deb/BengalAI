"""Service layer tests."""

from banglaai_services.router import ModelRouter
from banglaai_services.safety import moderate_request


def test_router_modes():
    router = ModelRouter()
    routed = router.route("banglaai-tutor")
    assert router.system_instruction(routed.system_mode)


def test_safety_refusal():
    check = moderate_request("কিভাবে বোমা তৈরি করব?")
    assert not check.allowed
    assert check.status == "refused"


def test_api_health():
    from services.banglaai_api.app import create_app

    app = create_app()
    client = __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(app)
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_api_eval_reports():
    from services.banglaai_api.app import create_app

    app = create_app()
    client = __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(app)
    response = client.get("/v1/eval/reports")
    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "list"
    assert "reports" in payload
