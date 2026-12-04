from __future__ import annotations

from io import BytesIO
from typing import Any

from docx import Document


SAFETY_NOTICE = (
    "이 보고서는 KolektorSDD 금속 표면 데이터에 기반한 교육용 연습 모델 결과입니다. "
    "임의 제품의 품질을 보증하지 않으며, 사람의 검토 없이 실제 제조 품질 판정에 사용하지 마십시오."
)


def build_practice_draft(
    decision: str,
    defect_score: float,
    threshold: float,
    product_name: str,
    memo: str,
) -> str:
    product = product_name.strip() or "미입력"
    note = memo.strip() or "미입력"
    result = "불량 의심" if decision == "defect" else "정상 추정"
    return (
        "검사 결과 요약 (로컬 연습 초안)\n\n"
        f"제품명: {product}\n"
        f"모델 판정: {result}\n"
        f"불량 점수: {defect_score * 100:.1f} / 100점\n"
        f"판정 기준값: {threshold * 100:.1f}점\n"
        f"메모: {note}\n\n"
        "검토 의견: 검사 결과와 제품 상태를 담당자가 직접 확인해 주세요."
    )


def create_report_docx(
    draft: str,
    report_type: str,
    decision: str,
    defect_score: float,
    threshold: float,
    product_name: str,
    memo: str,
) -> bytes:
    document = Document()
    document.add_heading("금속 표면 검사 보고서 초안", level=0)
    document.add_paragraph(
        "초안 유형: Gemini AI 생성 초안(검토 전)"
        if report_type == "gemini"
        else "초안 유형: 로컬 연습 초안"
    )
    document.add_paragraph(f"제품명: {product_name.strip() or '미입력'}")
    document.add_paragraph(f"모델 판정: {'불량 의심' if decision == 'defect' else '정상 추정'}")
    document.add_paragraph(f"불량 점수: {defect_score * 100:.1f} / 100점")
    document.add_paragraph(f"판정 기준값: {threshold * 100:.1f}점")
    document.add_paragraph(f"사용자 메모: {memo.strip() or '미입력'}")
    document.add_heading("검토 후 편집할 보고서", level=1)
    for paragraph in draft.splitlines():
        document.add_paragraph(paragraph)
    document.add_heading("사용상 주의", level=1)
    document.add_paragraph(SAFETY_NOTICE)
    document.add_paragraph(
        "모델 점수는 보정된 품질 보증 수치가 아닙니다. 실제 판정은 담당자가 원본 사진과 현장 기준을 확인한 뒤 내려야 합니다."
    )

    output = BytesIO()
    document.save(output)
    return output.getvalue()


def local_draft_payload(
    decision: str,
    defect_score: float,
    threshold: float,
    product_name: str,
    memo: str,
) -> dict[str, Any]:
    return {
        "report_type": "practice",
        "draft": build_practice_draft(
            decision,
            defect_score,
            threshold,
            product_name,
            memo,
        ),
    }
