from __future__ import annotations

import asyncio
from io import BytesIO
import json
from types import SimpleNamespace

import httpx
import joblib
import numpy as np
from docx import Document
from google.genai._interactions import GeminiNextGenAPIClientError
from PIL import Image

from vision_app import api
from vision_app.api import create_app


class FixedClassifier:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        assert features.shape[0] == 1
        return np.asarray([[0.25, 0.75]])


def _jpeg_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (96, 32), color=(90, 120, 160)).save(output, format="JPEG")
    return output.getvalue()


class SyncASGIClient:
    def __init__(self, app):
        self.app = app

    async def _request(self, method, url, **kwargs):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://testserver",
        ) as client:
            return await client.request(method, url, **kwargs)

    def post(self, url, **kwargs):
        return asyncio.run(self._request("POST", url, **kwargs))

    def get(self, url, **kwargs):
        return asyncio.run(self._request("GET", url, **kwargs))


def _client(tmp_path) -> SyncASGIClient:
    model_path = tmp_path / "model.joblib"
    joblib.dump(
        {
            "model": FixedClassifier(),
            "threshold": 0.6,
            "positive_class": 1,
            "preprocessing": {"feature_length": 1000},
        },
        model_path,
    )
    manifest_path = tmp_path / "sample_manifest.json"
    manifest_path.write_text("[]", encoding="utf-8")
    return SyncASGIClient(create_app(model_path, manifest_path))


def test_upload_runs_model_inference_without_mask(tmp_path) -> None:
    client = _client(tmp_path)

    response = client.post(
        "/api/infer",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json()["decision"] == "defect"
    assert response.json()["defect_score"] == 0.75
    assert response.json()["threshold"] == 0.6
    assert "mask" not in response.json()


def test_saved_model_is_available_to_the_app_and_sample_route() -> None:
    client = SyncASGIClient(api.app)

    health = client.get("/health")
    home = client.get("/")
    samples = client.get("/api/samples")
    prediction = client.post("/api/samples/normal-01/inspect")
    sample_image = client.get("/api/samples/normal-01/image")
    upload_prediction = client.post(
        "/api/infer",
        files={"file": ("uploaded.jpg", sample_image.content, "image/jpeg")},
    )

    assert health.status_code == 200
    assert health.json()["model_ready"] is True
    assert home.status_code == 200
    assert "표면 검사 연습실" in home.text
    assert samples.status_code == 200
    assert len(samples.json()) == 6
    assert prediction.status_code == 200
    assert prediction.json()["reference_label"] == 0
    assert prediction.json()["decision"] in {"normal", "defect"}
    assert 0.0 <= prediction.json()["defect_score"] <= 1.0
    assert sample_image.status_code == 200
    assert upload_prediction.status_code == 200
    assert upload_prediction.json()["decision"] == prediction.json()["decision"]
    assert upload_prediction.json()["defect_score"] == prediction.json()["defect_score"]


def test_missing_model_is_reported_as_unavailable(tmp_path) -> None:
    manifest_path = tmp_path / "missing_manifest.json"
    client = SyncASGIClient(create_app(tmp_path / "missing_model.joblib", manifest_path))

    health = client.get("/health")
    prediction = client.post(
        "/api/infer",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
    )

    assert health.json()["status"] == "model_missing"
    assert prediction.status_code == 503


def test_non_jpeg_upload_is_rejected(tmp_path) -> None:
    client = _client(tmp_path)

    response = client.post(
        "/api/infer",
        files={"file": ("sample.png", b"not a jpeg", "image/png")},
    )

    assert response.status_code == 422


def test_upload_above_deployment_safe_limit_is_rejected(tmp_path) -> None:
    client = _client(tmp_path)
    response = client.post(
        "/api/infer",
        files={
            "file": (
                "large.jpg",
                b"\xff\xd8" + b"x" * (4 * 1024 * 1024),
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 413


def test_report_modes_are_explicit_and_key_is_not_echoed(tmp_path) -> None:
    client = _client(tmp_path)
    payload = {
        "api_key": "",
        "product_name": "연습 부품",
        "memo": "검토 메모",
        "decision": "defect",
        "defect_score": 0.75,
        "threshold": 0.6,
    }

    exercise = client.post("/api/report", json=payload)
    rejected = client.post(
        "/api/report",
        json={**payload, "api_key": "user-secret-key"},
    )

    assert exercise.status_code == 200
    assert exercise.json()["report_type"] == "practice"
    assert "로컬 연습 초안" in exercise.json()["draft"]
    assert rejected.status_code == 400
    assert "user-secret-key" not in rejected.text


def test_invalid_or_failed_gemini_keys_never_appear_in_error_responses(
    tmp_path,
    monkeypatch,
) -> None:
    client = _client(tmp_path)
    oversized_key = "private-key-" * 50
    invalid = client.post(
        "/api/report",
        json={
            "api_key": oversized_key,
            "decision": "normal",
            "defect_score": 0.1,
            "threshold": 0.6,
        },
    )
    private_key = "transient-secret"

    class FailedInteractions:
        def create(self, **kwargs):
            raise GeminiNextGenAPIClientError(f"invalid key {private_key}")

    class FailedClient:
        def __init__(self, api_key):
            self.interactions = FailedInteractions()

        def close(self):
            pass

    monkeypatch.setattr(api.genai, "Client", FailedClient)
    provider_error = client.post(
        "/api/report",
        json={
            "api_key": private_key,
            "decision": "normal",
            "defect_score": 0.1,
            "threshold": 0.6,
            "confirmed_free_tier_data_use": True,
        },
    )

    assert invalid.status_code == 422
    assert oversized_key not in invalid.text
    assert provider_error.status_code == 502
    assert private_key not in provider_error.text
    assert "report_type" not in provider_error.text


def test_gemini_receives_only_result_and_user_text_without_images(
    tmp_path,
    monkeypatch,
) -> None:
    client = _client(tmp_path)
    calls = []

    class FakeInteractions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_text="검토가 필요한 AI 초안")

    class FakeClient:
        def __init__(self, api_key):
            calls.append({"api_key": api_key})
            self.interactions = FakeInteractions()

        def close(self):
            calls.append({"closed": True})

    monkeypatch.setattr(api.genai, "Client", FakeClient)
    response = client.post(
        "/api/report",
        json={
            "api_key": "temporary-user-key",
            "product_name": "연습 부품",
            "memo": "기밀이 아닌 연습 메모",
            "decision": "defect",
            "defect_score": 0.75,
            "threshold": 0.6,
            "confirmed_free_tier_data_use": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["report_type"] == "gemini"
    assert "temporary-user-key" not in response.text
    request = next(item for item in calls if "input" in item)
    sent_fields = json.loads(request["input"])
    assert set(sent_fields) == {"inspection_result", "product_name", "memo"}
    assert request["store"] is False
    assert "photo" not in request["input"].lower()
    assert {"closed": True} in calls


def test_gemini_endpoint_rejects_photo_fields(tmp_path) -> None:
    client = _client(tmp_path)
    response = client.post(
        "/api/report",
        json={
            "api_key": "",
            "decision": "normal",
            "defect_score": 0.1,
            "threshold": 0.6,
            "photo_bytes": "must not be accepted",
        },
    )

    assert response.status_code == 422


def test_docx_contains_edited_draft_and_safety_notice(tmp_path) -> None:
    client = _client(tmp_path)
    response = client.post(
        "/api/report/docx",
        json={
            "report_type": "practice",
            "draft": "사람이 수정한 보고서 내용",
            "product_name": "연습 부품",
            "memo": "",
            "decision": "normal",
            "defect_score": 0.1,
            "threshold": 0.6,
        },
    )

    assert response.status_code == 200
    document = Document(BytesIO(response.content))
    paragraphs = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "사람이 수정한 보고서 내용" in paragraphs
    assert "임의 제품의 품질을 보증하지 않으며" in paragraphs
