# 표면 검사 연습실

KolektorSDD 금속 표면 이미지를 바탕으로 정상/불량 분류기를 직접 학습하고, 사진·웹캠·고정 샘플을 검사하는 교육용 웹앱입니다. 앱은 HTML/CSS/JavaScript와 FastAPI로 구성됩니다.

> **교육용 한계:** 이 모델은 KolektorSDD 금속 표면 데이터에 기반한 연습 모델입니다. 임의 제품의 품질을 보증하지 않으며, 사람의 검토 없이 실제 제조 품질 판정에 사용하지 마세요. 점수는 보정된 품질 보증 수치가 아닙니다.

## 1. 데이터와 모델

- 원본은 `data/KolektorSDD/kosXX/`에 둡니다. 프로그램은 JPG와 같은 stem의 `_label.bmp`만 짝지으며 원본 파일을 이동하거나 수정하지 않습니다.
- 마스크에 0보다 큰 픽셀이 하나라도 있으면 불량(1), 모두 0이면 정상(0)입니다. 최초 확인 당시 `labels.csv`가 없어 `python train.py`가 이를 검증·생성합니다.
- 모든 `kosXX` 그룹은 train/validation/test 가운데 한 곳에만 배치됩니다. 기본 seed는 42입니다.
- 그레이스케일 HOG와 밝기 통계로 특징을 만들고 train 데이터에만 StandardScaler를 fit합니다. `class_weight="balanced"` LogisticRegression을 CPU로 학습합니다.
- threshold는 validation 불량 F1 기준으로 선택합니다. test는 모델과 threshold가 고정된 뒤 최종 평가에만 사용합니다.

학습이 끝나면 다음 파일이 생성됩니다.

- `labels.csv`: 이미지/마스크 상대 경로, 정답, 그룹 (로컬 전용)
- `artifacts/splits.csv`, `artifacts/split_summary.json`: 고정 seed 그룹 분할 (로컬 전용)
- `artifacts/evaluation.json`, `artifacts/evaluation.md`: 실제 test 지표와 혼동행렬 (로컬 전용)
- `models/model.joblib`, `models/preprocessing.json`, `models/feature_extraction.py`: 추론 모델, scaler, threshold, 전처리 규격과 학습·추론 공용 전처리 코드 스냅샷
- `models/sample_manifest.json`, `web/samples/`: test에서 정답별로 순서대로 뽑은 JPG 최대 3장씩. 모델이 맞힌 사례만 선택하지 않으며 마스크는 포함하지 않습니다.

## 2. Windows 11 / VS Code / Python 3.13 실행

프로젝트 폴더에서 PowerShell을 열고 환경을 준비합니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### 모델 학습

```powershell
.\.venv\Scripts\python.exe train.py
```

먼저 이미지·마스크 개수와 라벨 분포, 그룹 분할을 확인하고 CPU 학습과 test 평가를 실행합니다. 기본 seed는 42이며 필요하면 `--seed 123`처럼 지정할 수 있습니다.

### 웹앱 실행

새 PowerShell 창에서 프로젝트 폴더로 이동한 뒤 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

브라우저에서 `http://localhost:8000`을 엽니다. 개발 중 자동 재시작이 필요하면 마지막 명령에 `--reload`를 추가하세요. 카메라는 HTTPS 또는 localhost에서만 사용할 수 있습니다. VS Code에서 `.venv`를 Python 인터프리터로 선택하면 터미널과 테스트가 같은 환경을 사용합니다.

모델이 없는 상태로 앱을 열면 `/health`에서 `model_missing`을 반환하고, 검사 요청은 학습을 요구하는 오류로 응답합니다. 학습 단계에서 오류가 나면 원본 데이터·마스크의 일치 및 폴더 구조를 먼저 확인하세요.

## 3. 검사·보고서 사용

1. JPG를 올리거나 정답별 고정 샘플을 선택하고, 카메라 촬영을 사용할 수 있습니다.
2. 결과는 저장된 모델의 실제 추론입니다. 표시 점수(0~100)는 정확도나 보정된 실제 불량 확률이 아니며, threshold에 따라 정상 추정/불량 의심을 구분합니다.
3. 제품명과 메모는 선택 입력입니다. 키 없이 만들면 **로컬 연습 초안**, 키를 넣어 성공하면 **Gemini AI 초안·검토 전**으로 표시됩니다.
4. 사람이 내용을 검토·수정한 뒤 Word(.docx)를 다운로드합니다.

Gemini 기본 모델 후보는 `gemini-3.5-flash-lite`입니다. 구현 시 사용 SDK와 API 규격을 재확인했습니다. 사용자가 입력한 키는 브라우저 저장소나 서버 파일에 저장하지 않으며, “키 지우기”를 누르면 입력 상태가 비워집니다. 키를 입력한 경우 검사 결과·제품명·메모만 Gemini로 보내고, 사진·카메라 프레임·파일명·경로·마스크는 보내지 않습니다. 요청은 `store=False`로 전달합니다.

공식 안내상 무료 티어 입력 내용은 Google 제품 개선에 사용될 수 있습니다. 동의 확인란을 선택하기 전에 안내를 읽고, 제조 기밀·고객 정보와 같은 민감한 내용은 제품명이나 메모에 입력하지 마세요. 무료 사용도 모델별 접근·요청 한도가 있으며 변동될 수 있습니다. 현재 요금·한도·약관은 [Gemini 모델/가격 문서](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite.md)에서 다시 확인하세요. 실패한 Gemini 요청은 성공으로 표시하지 않습니다.

Gemini 초안 요청에서 서버/SDK 오류가 나면 가상환경의 의존성을 갱신하고 서버를 재시작하세요.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

현재 Interactions API 규격은 `google-genai` 2.0 이상이 필요합니다. 앱을 실행 중인 PowerShell에서 `Ctrl+C`로 종료한 뒤 웹앱 실행 명령을 다시 실행하세요.

## 4. 테스트

```powershell
.\.venv\Scripts\python.exe -m pytest
```

테스트는 라벨/마스크 규칙, 그룹 분할 재현성과 누수, scaler fit 범위, validation threshold, 실제 모델 추론 응답, Gemini 요청 데이터 경계, 키 오류 응답, DOCX 안전 문구를 확인합니다. 웹캠 권한과 실제 스마트폰 촬영은 HTTPS/localhost를 지원하는 브라우저에서 수동 확인해야 합니다.

## 5. GitHub와 Vercel 배포

전체 학습 데이터와 로컬 학습 결과는 `.gitignore`에서 제외됩니다. 배포할 때는 학습을 완료한 뒤 `models/model.joblib`, `models/preprocessing.json`, `models/sample_manifest.json`, `web/samples/*.jpg`가 존재하는지 확인하고 애플리케이션 소스와 함께 GitHub에 올립니다. `data/`, `labels.csv`, `artifacts/`, API 키는 저장소에 추가하지 마세요.

1. GitHub에 비공개 또는 공개 저장소를 만들고 프로젝트 폴더를 push합니다. GitHub Desktop 또는 VS Code Source Control을 사용할 수 있습니다.
2. Vercel에서 **Add New Project → Import Git Repository**로 저장소를 연결하고 배포합니다. Vercel은 `requirements.txt`와 `.python-version`의 Python 3.13 설정을 사용하도록 구성되어 있습니다.
3. 배포 빌드의 파일 목록에 `data/`, `labels.csv`, `artifacts/`가 없는지 확인합니다. `vercel.json`은 해당 파일/폴더를 Python 함수 번들에서 제외합니다. 모델과 소수 JPG 샘플은 앱 실행에 필요하므로 포함합니다.
4. 배포 주소에서 모델 상태, JPG 업로드, 샘플 검사, DOCX 다운로드를 확인합니다. 카메라 권한은 HTTPS에서 확인하세요. 사용자별 Gemini 키를 서버 환경변수로 등록하지 않습니다.

현재 [Vercel 공식 Python Runtime 문서](https://vercel.com/docs/functions/runtimes/python)는 FastAPI ASGI 앱과 Python 3.13을 지원하며, 표준 Python 함수 번들 한도는 압축 해제 기준 500MB로 안내합니다. [Functions 제한 문서](https://vercel.com/docs/functions/limitations)는 기본 요청 본문을 4.5MB까지로 안내하므로 앱 업로드를 4MB로 제한했습니다. 실제 배포 빌드에서 의존성·모델 크기, 실행시간, 응답시간을 확인해야 합니다. 본 프로젝트에서는 Vercel 계정 인증과 GitHub 저장소가 제공되지 않아 실제 배포를 수행하지 않았습니다. Gemini 실제 API 호출 및 PC·스마트폰 카메라 촬영도 사용자 개인 키와 장치가 없어 검증하지 않았습니다. 배포 제약이나 오류가 발생하면 숨기지 말고 로컬 실행을 사용하세요.

## 기준 문서

- [PRD.md](./PRD.md): 요구사항 및 안전·무결성 기준
- [TASKS.md](./TASKS.md): 구현 순서 및 검증 체크리스트
- [STATUS.md](./STATUS.md): 현재 구현·검증 상태
- [AGENTS.md](./AGENTS.md): 후속 수정 작업 지침
