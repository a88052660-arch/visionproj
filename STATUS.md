# 진행 상태

## 구현 및 로컬 검증

**모델 학습과 로컬 앱 구현 완료.** 사용 환경은 `.venv`의 Python 3.13.16이며 CPU로 학습했다.

- 데이터: JPG/마스크 399쌍, `kos01`~`kos50` 50개 그룹. 라벨은 정상 347, 불량 52.
- Split(seed 42): train 287장/36 그룹, validation 56장/7 그룹, test 56장/7 그룹. 그룹 간 겹침은 없다.
- 모델: grayscale HOG+밝기 특징, `StandardScaler`는 train에만 fit, `class_weight="balanced"` LogisticRegression. Validation으로 threshold를 고른 뒤 test를 평가했다.
- Test 결과: accuracy 0.9286, 불량 precision 1.0000, 불량 recall 0.4286, F1 0.6000, threshold 0.337881. 혼동행렬(실제 행/예측 열)은 `[[49, 0], [4, 3]]`.
- Test에서 놓친 불량 4건: `kos06/Part7.jpg`, `kos35/Part5.jpg`, `kos44/Part6.jpg`, `kos50/Part4.jpg`. 불량 recall이 낮으므로 실제 제조 품질 판단에 사용하면 안 된다.
- 테스트: `pytest -q` 결과 **21 passed**. 데이터·그룹 누수·scaler fit·test 지표·보고서/키 처리·저장 모델 추론 등을 포함한다.
- 브라우저에서 로컬 샘플 검사, 연습 초안과 DOCX 흐름을 확인했다. 카메라 stream은 모의 테스트로 track 해제를 확인했다.
- Gemini Interactions API 구형 SDK(1.75.0)에서 발생한 400 오류를 확인해 의존성을 2.0 이상으로 올렸고, 현재 2.34.0이다. 새 SDK의 provider 오류가 키를 노출하지 않는 JSON 502 응답으로 전달되는지 확인했다.

## 산출물

- [artifacts/evaluation.md](./artifacts/evaluation.md), [artifacts/error_cases.csv](./artifacts/error_cases.csv): 실제 지표와 오분류 기록
- [artifacts/splits.csv](./artifacts/splits.csv), [artifacts/split_summary.json](./artifacts/split_summary.json): seed가 기록된 그룹 분할
- [models/model.joblib](./models/model.joblib), [models/preprocessing.json](./models/preprocessing.json), [models/feature_extraction.py](./models/feature_extraction.py): 추론 모델과 일치하는 전처리 코드/규격
- [models/sample_manifest.json](./models/sample_manifest.json), [web/samples/](./web/samples): test에서 순서대로 고른 소수 예시 이미지

## 검증하지 않은 항목

- 사용자 API 키로 실제 Gemini 초안 생성: 미검증. 사용자 키 대신 모의 실패와 잘못된 테스트 키를 사용해 안전한 오류 응답만 확인했다.
- 실제 PC/스마트폰 카메라 촬영: 미검증. 모의 stream에서 track 정리만 확인했다.
- GitHub push 및 Vercel 실제 빌드/배포: 미실행. 이 폴더는 Git 저장소가 아니다.
- DOCX는 API 응답과 생성 파일 내용을 자동 검증했으나 Microsoft Word 데스크톱에서 직접 열어보지는 않았다.

## 로컬 실행

프로젝트 폴더의 PowerShell에서 모델 학습:

```powershell
.\.venv\Scripts\python.exe train.py
```

웹앱 실행(새 PowerShell 창):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

그 다음 `http://localhost:8000` 접속. 새 가상환경 설치와 전체 안내는 [README.md](./README.md)에 있다.
