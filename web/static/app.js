"use strict";

const elements = {
  modelStatus: document.querySelector("#model-status"),
  sampleSelect: document.querySelector("#sample-select"),
  inspectSample: document.querySelector("#inspect-sample"),
  photoFile: document.querySelector("#photo-file"),
  openCamera: document.querySelector("#open-camera"),
  closeCamera: document.querySelector("#close-camera"),
  capturePhoto: document.querySelector("#capture-photo"),
  cameraPanel: document.querySelector("#camera-panel"),
  cameraVideo: document.querySelector("#camera-video"),
  cameraCanvas: document.querySelector("#camera-canvas"),
  originalImage: document.querySelector("#original-image"),
  emptyImage: document.querySelector("#empty-image"),
  inferenceStatus: document.querySelector("#inference-status"),
  resultCard: document.querySelector("#result-card"),
  decisionLabel: document.querySelector("#decision-label"),
  referenceLabel: document.querySelector("#reference-label"),
  scoreValue: document.querySelector("#score-value"),
  scoreMeter: document.querySelector("#score-meter"),
  thresholdMarker: document.querySelector("#threshold-marker"),
  thresholdCaption: document.querySelector("#threshold-caption"),
  productName: document.querySelector("#product-name"),
  memo: document.querySelector("#inspection-memo"),
  geminiKey: document.querySelector("#gemini-key"),
  clearKey: document.querySelector("#clear-key"),
  freeTierConsent: document.querySelector("#free-tier-consent"),
  createDraft: document.querySelector("#create-draft"),
  downloadDocx: document.querySelector("#download-docx"),
  reportStatus: document.querySelector("#report-status"),
  reportDraft: document.querySelector("#report-draft"),
  draftType: document.querySelector("#draft-type"),
};

const state = {
  samples: [],
  inspection: null,
  reportType: null,
  mediaStream: null,
  cameraRequestId: 0,
  previewUrl: null,
};

function setStatus(element, message, isError = false) {
  element.textContent = message;
  element.dataset.error = String(isError);
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error("서버 응답을 읽을 수 없습니다.");
  }
  if (!response.ok) {
    throw new Error(payload.detail || `요청에 실패했습니다 (${response.status}).`);
  }
  return payload;
}

function showImage(url) {
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }
  elements.originalImage.src = url;
  elements.originalImage.hidden = false;
  elements.emptyImage.hidden = true;
}

function showInference(result) {
  state.inspection = {
    decision: result.decision,
    defect_score: result.defect_score,
    threshold: result.threshold,
  };
  elements.resultCard.hidden = false;
  elements.decisionLabel.textContent =
    result.decision === "defect" ? "불량 의심" : "정상 추정";
  elements.decisionLabel.className =
    result.decision === "defect" ? "decision-defect" : "decision-normal";
  elements.scoreValue.textContent = `${(result.defect_score * 100).toFixed(1)} / 100점`;
  elements.scoreMeter.style.width = `${Math.max(0, Math.min(100, result.defect_score * 100))}%`;
  elements.thresholdMarker.style.left = `${Math.max(0, Math.min(100, result.threshold * 100))}%`;
  elements.thresholdCaption.textContent = `판정 기준 ${(result.threshold * 100).toFixed(1)}점`;
  if (Number.isInteger(result.reference_label)) {
    elements.referenceLabel.textContent =
      `참고 정답: ${result.reference_label === 1 ? "불량" : "정상"}`;
    elements.referenceLabel.hidden = false;
  } else {
    elements.referenceLabel.hidden = true;
  }
  elements.createDraft.disabled = false;
  setStatus(elements.inferenceStatus, "실제 저장 모델의 추론 결과입니다.");
  setStatus(elements.reportStatus, "검사 결과를 바탕으로 초안을 만들 수 있습니다.");
}

async function inspectUpload(file) {
  if (!file) return;
  if (!["image/jpeg", "image/pjpeg"].includes(file.type) && !/\.(jpe?g)$/i.test(file.name)) {
    setStatus(elements.inferenceStatus, "JPG/JPEG 사진만 선택해 주세요.", true);
    return;
  }
  if (file.size > 4 * 1024 * 1024) {
    setStatus(elements.inferenceStatus, "사진은 4MB 이하여야 합니다.", true);
    return;
  }

  showImage(URL.createObjectURL(file));
  state.previewUrl = elements.originalImage.src.startsWith("blob:")
    ? elements.originalImage.src
    : null;
  elements.resultCard.hidden = true;
  elements.referenceLabel.hidden = true;
  setStatus(elements.inferenceStatus, "사진을 검사하고 있습니다.");

  const formData = new FormData();
  formData.append("file", file, "inspection.jpg");
  try {
    const result = await requestJson("/api/infer", { method: "POST", body: formData });
    showInference(result);
  } catch (error) {
    setStatus(elements.inferenceStatus, error.message, true);
  }
}

async function inspectSample() {
  const sample = state.samples.find((item) => item.id === elements.sampleSelect.value);
  if (!sample) {
    setStatus(elements.inferenceStatus, "먼저 시험 샘플을 선택해 주세요.", true);
    return;
  }
  showImage(sample.image_url);
  elements.resultCard.hidden = true;
  setStatus(elements.inferenceStatus, "고정 샘플을 검사하고 있습니다.");
  try {
    const result = await requestJson(`/api/samples/${encodeURIComponent(sample.id)}/inspect`, {
      method: "POST",
    });
    showInference(result);
  } catch (error) {
    setStatus(elements.inferenceStatus, error.message, true);
  }
}

async function loadSamples() {
  try {
    const [health, samples] = await Promise.all([
      requestJson("/health"),
      requestJson("/api/samples"),
    ]);
    elements.modelStatus.textContent = health.model_ready ? "모델 준비됨" : "모델 미학습";
    elements.modelStatus.dataset.ready = String(health.model_ready);
    elements.sampleSelect.replaceChildren();

    for (const [label, labelText] of [[0, "정상 정답 샘플"], [1, "불량 정답 샘플"]]) {
      const group = document.createElement("optgroup");
      group.label = labelText;
      for (const sample of samples.filter((item) => item.reference_label === label)) {
        const option = document.createElement("option");
        option.value = sample.id;
        option.textContent = sample.id;
        group.append(option);
      }
      if (group.children.length) elements.sampleSelect.append(group);
    }

    state.samples = samples;
    elements.sampleSelect.disabled = samples.length === 0;
    elements.inspectSample.disabled = samples.length === 0 || !health.model_ready;
    if (!health.model_ready) {
      setStatus(elements.inferenceStatus, "모델이 준비되지 않았습니다. README의 학습 명령을 먼저 실행하세요.", true);
    } else if (samples.length === 0) {
      setStatus(elements.inferenceStatus, "배포 시험 샘플이 없습니다. 학습을 다시 실행하세요.", true);
    }
  } catch (error) {
    elements.modelStatus.textContent = "서버 연결 실패";
    elements.modelStatus.dataset.ready = "false";
    elements.inspectSample.disabled = true;
    setStatus(elements.inferenceStatus, error.message, true);
  }
}

function stopCamera() {
  state.cameraRequestId += 1;
  if (state.mediaStream) {
    for (const track of state.mediaStream.getTracks()) track.stop();
    state.mediaStream = null;
  }
  elements.cameraVideo.srcObject = null;
  elements.cameraPanel.hidden = true;
}

async function openCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus(elements.inferenceStatus, "이 브라우저에서는 카메라를 사용할 수 없습니다.", true);
    return;
  }
  if (state.mediaStream) stopCamera();
  const requestId = ++state.cameraRequestId;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" } },
    });
    if (requestId !== state.cameraRequestId) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    state.mediaStream = stream;
    elements.cameraVideo.srcObject = stream;
    elements.cameraPanel.hidden = false;
    await elements.cameraVideo.play();
    setStatus(elements.inferenceStatus, "촬영할 표면을 화면에 맞춰 주세요.");
  } catch (error) {
    stopCamera();
    const message = error.name === "NotAllowedError"
      ? "카메라 권한이 거부되었습니다. 브라우저 권한을 확인해 주세요."
      : "카메라를 열지 못했습니다. HTTPS/localhost와 카메라 연결을 확인해 주세요.";
    setStatus(elements.inferenceStatus, message, true);
  }
}

function canvasToJpeg(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error("사진을 만들지 못했습니다."))),
      "image/jpeg",
      0.92,
    );
  });
}

async function captureAndInspect() {
  try {
    const video = elements.cameraVideo;
    if (!video.videoWidth || !video.videoHeight) {
      throw new Error("카메라 영상이 아직 준비되지 않았습니다.");
    }
    const canvas = elements.cameraCanvas;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await canvasToJpeg(canvas);
    const image = new File([blob], "camera-capture.jpg", { type: "image/jpeg" });
    stopCamera();
    await inspectUpload(image);
  } catch (error) {
    setStatus(elements.inferenceStatus, error.message, true);
  } finally {
    stopCamera();
  }
}

async function createDraft() {
  if (!state.inspection) {
    setStatus(elements.reportStatus, "먼저 사진 검사를 완료해 주세요.", true);
    return;
  }
  const key = elements.geminiKey.value;
  if (key.trim() && !elements.freeTierConsent.checked) {
    setStatus(elements.reportStatus, "무료 티어 데이터 이용 안내를 확인해 주세요.", true);
    return;
  }
  elements.createDraft.disabled = true;
  setStatus(elements.reportStatus, key.trim() ? "Gemini 초안을 요청하고 있습니다." : "로컬 연습 초안을 만들고 있습니다.");
  try {
    const response = await requestJson("/api/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        api_key: key,
        product_name: elements.productName.value,
        memo: elements.memo.value,
        ...state.inspection,
        confirmed_free_tier_data_use: elements.freeTierConsent.checked,
      }),
    });
    state.reportType = response.report_type;
    elements.reportDraft.value = response.draft;
    elements.reportDraft.disabled = false;
    elements.downloadDocx.disabled = false;
    elements.draftType.textContent =
      response.report_type === "gemini" ? "Gemini AI 초안 · 검토 전" : "로컬 연습 초안";
    setStatus(
      elements.reportStatus,
      response.report_type === "gemini"
        ? "Gemini가 만든 검토 전 초안입니다. 사실과 표현을 직접 확인해 주세요."
        : "로컬 템플릿으로 만든 연습 초안입니다. AI 생성 결과가 아닙니다.",
    );
  } catch (error) {
    setStatus(elements.reportStatus, error.message, true);
  } finally {
    elements.createDraft.disabled = false;
  }
}

async function downloadDocx() {
  if (!state.inspection || !state.reportType || !elements.reportDraft.value.trim()) {
    setStatus(elements.reportStatus, "먼저 초안을 만들고 확인해 주세요.", true);
    return;
  }
  try {
    const response = await fetch("/api/report/docx", {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        report_type: state.reportType,
        draft: elements.reportDraft.value,
        product_name: elements.productName.value,
        memo: elements.memo.value,
        ...state.inspection,
      }),
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || `Word 파일 생성에 실패했습니다 (${response.status}).`);
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "inspection_report.docx";
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatus(elements.reportStatus, "검토한 Word 보고서를 다운로드했습니다.");
  } catch (error) {
    setStatus(elements.reportStatus, error.message, true);
  }
}

elements.photoFile.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (state.mediaStream) stopCamera();
  await inspectUpload(file);
  event.target.value = "";
});
elements.inspectSample.addEventListener("click", inspectSample);
elements.openCamera.addEventListener("click", openCamera);
elements.closeCamera.addEventListener("click", stopCamera);
elements.capturePhoto.addEventListener("click", captureAndInspect);
elements.clearKey.addEventListener("click", () => {
  elements.geminiKey.value = "";
  elements.geminiKey.focus();
  setStatus(elements.reportStatus, "Gemini API 키 입력값을 지웠습니다.");
});
elements.createDraft.addEventListener("click", createDraft);
elements.downloadDocx.addEventListener("click", downloadDocx);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopCamera();
});
window.addEventListener("pagehide", stopCamera);
window.addEventListener("beforeunload", () => {
  stopCamera();
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
});

loadSamples();
