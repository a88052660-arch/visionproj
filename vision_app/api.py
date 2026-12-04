from __future__ import annotations

import asyncio
import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai._interactions import GeminiNextGenAPIClientError
from google.genai.errors import APIError
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from vision_app.features import ImageInputError, extract_features
from vision_app.reports import create_report_docx, local_draft_payload


ROOT_DIR = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT_DIR / "web"
STATIC_DIR = WEB_DIR / "static"
SAMPLE_DIR = WEB_DIR / "samples"
MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
SAMPLE_MANIFEST_PATH = ROOT_DIR / "models" / "sample_manifest.json"
MODEL_ID = "gemini-3.5-flash-lite"
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
SAMPLE_ID_PATTERN = re.compile(r"(normal|defect)-\d{2}")


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str | None = Field(default=None, max_length=512)
    product_name: str = Field(default="", max_length=200)
    memo: str = Field(default="", max_length=2000)
    decision: Literal["normal", "defect"]
    defect_score: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    confirmed_free_tier_data_use: bool = False


class ReportDocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_type: Literal["practice", "gemini"]
    draft: str = Field(min_length=1, max_length=20000)
    product_name: str = Field(default="", max_length=200)
    memo: str = Field(default="", max_length=2000)
    decision: Literal["normal", "defect"]
    defect_score: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)


def _load_model_bundle(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    bundle = joblib.load(path)
    required = {"model", "threshold", "positive_class", "preprocessing"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise RuntimeError(f"저장 모델 산출물 형식이 올바르지 않습니다: {path}")
    if not hasattr(bundle["model"], "predict_proba"):
        raise RuntimeError(f"저장 모델에 predict_proba가 없습니다: {path}")
    threshold = float(bundle["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise RuntimeError("저장된 판정 기준값이 0과 1 사이가 아닙니다.")
    return bundle


def _read_sample_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"시험 샘플 목록을 읽을 수 없습니다: {path}") from exc
    if not isinstance(manifest, list):
        raise RuntimeError("시험 샘플 목록 형식이 올바르지 않습니다.")
    seen: set[str] = set()
    for sample in manifest:
        if (
            not isinstance(sample, dict)
            or not isinstance(sample.get("id"), str)
            or SAMPLE_ID_PATTERN.fullmatch(sample["id"]) is None
            or sample.get("reference_label") not in (0, 1)
            or sample["id"] in seen
        ):
            raise RuntimeError("시험 샘플 목록에 잘못된 항목이 있습니다.")
        seen.add(sample["id"])
        sample_name = sample["id"].replace("-", "_") + ".jpg"
        if not (SAMPLE_DIR / sample_name).is_file():
            raise RuntimeError(f"시험 샘플 사진이 없습니다: {sample_name}")
    return manifest


def _prediction(bundle: dict[str, Any], image_bytes: bytes) -> dict[str, Any]:
    try:
        features = extract_features(image_bytes).reshape(1, -1)
    except ImageInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    model = bundle["model"]
    classes = np.asarray(model.classes_)
    positive_indices = np.flatnonzero(classes == 1)
    if len(positive_indices) != 1:
        raise RuntimeError("모델에 불량(1) 클래스가 정확히 하나 있어야 합니다.")
    score = float(model.predict_proba(features)[0, int(positive_indices[0])])
    threshold = float(bundle["threshold"])
    return {
        "decision": "defect" if score >= threshold else "normal",
        "defect_score": score,
        "threshold": threshold,
        "score_description": "0~1 범위의 모델 점수이며 정확도나 보정된 실제 불량 확률이 아닙니다.",
    }


def _generate_gemini_draft(request: ReportRequest) -> str:
    client = None
    try:
        client = genai.Client(api_key=request.api_key)
        response = client.interactions.create(
            model=MODEL_ID,
            input=json.dumps(
                {
                    "inspection_result": {
                        "decision": "불량 의심" if request.decision == "defect" else "정상 추정",
                        "defect_score_0_to_1": request.defect_score,
                        "threshold": request.threshold,
                    },
                    "product_name": request.product_name.strip(),
                    "memo": request.memo.strip(),
                },
                ensure_ascii=False,
            ),
            system_instruction=(
                "입력된 검사 결과, 제품명, 메모만 사용해 한국어 검사 보고서 초안을 작성하세요. "
                "입력에 없는 사실이나 품질 보증을 만들지 말고, 결과는 사람이 검토해야 할 초안임을 표시하세요."
            ),
            store=False,
        )
        text = response.output_text
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(
                status_code=502,
                detail="Gemini 응답에 보고서 초안이 없습니다. 다시 시도해 주세요.",
            )
        return text.strip()
    except (APIError, GeminiNextGenAPIClientError):
        raise HTTPException(
            status_code=502,
            detail=(
                "Gemini 요청이 실패했습니다. API 키, 모델 접근 권한, 무료 사용 한도를 확인해 주세요. "
                "사진은 전송하지 않았습니다."
            ),
        ) from None
    finally:
        if client is not None:
            client.close()


def create_app(
    model_path: Path = MODEL_PATH,
    sample_manifest_path: Path = SAMPLE_MANIFEST_PATH,
) -> FastAPI:
    bundle = _load_model_bundle(model_path)
    samples = _read_sample_manifest(sample_manifest_path)
    app = FastAPI(
        title="KolektorSDD 교육용 검사",
        docs_url=None,
        redoc_url=None,
    )
    app.state.model_bundle = bundle
    app.state.samples = samples

    @app.exception_handler(RequestValidationError)
    async def validation_error_response(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        safe_errors = [
            {
                "loc": error["loc"],
                "msg": error["msg"],
                "type": error["type"],
            }
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    @app.middleware("http")
    async def no_store_responses(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ready" if app.state.model_bundle is not None else "model_missing",
            "model_ready": app.state.model_bundle is not None,
        }

    @app.get("/api/samples")
    def list_samples() -> list[dict[str, Any]]:
        return [
            {
                "id": sample["id"],
                "reference_label": sample["reference_label"],
                "image_url": f"/api/samples/{sample['id']}/image",
            }
            for sample in app.state.samples
        ]

    @app.get("/api/samples/{sample_id}/image")
    def sample_image(sample_id: str) -> FileResponse:
        sample = next(
            (item for item in app.state.samples if item["id"] == sample_id),
            None,
        )
        if sample is None:
            raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")
        sample_path = SAMPLE_DIR / (sample_id.replace("-", "_") + ".jpg")
        return FileResponse(sample_path, media_type="image/jpeg")

    def require_model() -> dict[str, Any]:
        if app.state.model_bundle is None:
            raise HTTPException(
                status_code=503,
                detail="모델이 없습니다. Python 3.13 환경에서 먼저 학습을 실행하세요.",
            )
        return app.state.model_bundle

    @app.post("/api/infer")
    async def infer(file: UploadFile = File(...)) -> dict[str, Any]:
        bundle = require_model()
        image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="사진은 4MB 이하여야 합니다.")
        return _prediction(bundle, image_bytes)

    @app.post("/api/samples/{sample_id}/inspect")
    def inspect_sample(sample_id: str) -> dict[str, Any]:
        sample = next(
            (item for item in app.state.samples if item["id"] == sample_id),
            None,
        )
        if sample is None:
            raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")
        bundle = require_model()
        sample_path = SAMPLE_DIR / (sample_id.replace("-", "_") + ".jpg")
        return {
            **_prediction(bundle, sample_path.read_bytes()),
            "reference_label": sample["reference_label"],
        }

    @app.post("/api/report")
    async def create_report(request: ReportRequest) -> dict[str, str]:
        if not request.api_key or not request.api_key.strip():
            return local_draft_payload(
                request.decision,
                request.defect_score,
                request.threshold,
                request.product_name,
                request.memo,
            )
        if not request.confirmed_free_tier_data_use:
            raise HTTPException(
                status_code=400,
                detail="무료 티어 데이터 이용 안내를 확인한 뒤 Gemini 생성을 요청하세요.",
            )
        draft = await run_in_threadpool(_generate_gemini_draft, request)
        return {"report_type": "gemini", "draft": draft}

    @app.post("/api/report/docx")
    def download_report(request: ReportDocumentRequest) -> StreamingResponse:
        content = create_report_docx(
            draft=request.draft,
            report_type=request.report_type,
            decision=request.decision,
            defect_score=request.defect_score,
            threshold=request.threshold,
            product_name=request.product_name,
            memo=request.memo,
        )
        return StreamingResponse(
            BytesIO(content),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": 'attachment; filename="inspection_report.docx"'},
        )

    return app


app = create_app()
