"use strict";

const form = document.querySelector("#measurement-form");
const modelSelect = document.querySelector("#model");
const submit = document.querySelector("#submit-prediction");
const submitLabel = document.querySelector("#submit-label");
const formError = document.querySelector("#form-error");
const reportButton = document.querySelector("#print-report");
const announcements = document.querySelector("#announcements");
const radar = document.querySelector("#radar");
const languageButtons = document.querySelectorAll("[data-language]");

const features = [
  { key: "Glucose", unit: "mg/dL", zeroMissing: true },
  { key: "BloodPressure", unit: "mmHg", zeroMissing: true },
  { key: "BMI", unit: "kg/m²", zeroMissing: true },
  { key: "Age" },
  { key: "Insulin", unit: "µU/mL", zeroMissing: true },
  { key: "SkinThickness", unit: "mm", zeroMissing: true },
  { key: "Pregnancies" },
  { key: "DiabetesPedigreeFunction" },
];
const sample = {
  Pregnancies: 6,
  Glucose: 148,
  BloodPressure: 72,
  SkinThickness: 35,
  BMI: 33.6,
  DiabetesPedigreeFunction: 0.627,
  Age: 50,
};

// Each feature has a form label, a short name for the table, an optional radar axis
// name and, where it differs by language, a unit.
const strings = {
  vi: {
    locale: "vi-VN",
    title: "Sàng lọc nguy cơ tiểu đường | Pima",
    skipLink: "Đến form nhập chỉ số",
    brandLabel: "Pima, trang chủ",
    navLabel: "Điều hướng",
    navInputs: "Nhập chỉ số",
    navResult: "Kết quả",
    languageLabel: "Ngôn ngữ",
    eyebrow: "Mô hình Pima Indians Diabetes",
    pageTitle: "Sàng lọc nguy cơ tiểu đường",
    intro: "Nhập các chỉ số đo để xem điểm dự đoán và đối chiếu với phân bố trong tập huấn luyện.",
    inputHeading: "Chỉ số đầu vào",
    loadSample: "Điền mẫu",
    modelLabel: "Mô hình dự đoán",
    loadingModels: "Đang tải mô hình…",
    modelsFailed: "Không tải được mô hình",
    placeholder: "Chưa nhập",
    helpNote: "Dùng đường huyết tương sau 2 giờ nghiệm pháp OGTT.",
    submit: "Chạy dự đoán",
    submitBusy: "Đang dự đoán…",
    reset: "Xóa dữ liệu",
    resultHeading: "Kết quả sàng lọc",
    resultHint: "Điểm và ngưỡng quyết định từ checkpoint.",
    print: "In / lưu PDF",
    emptyTitle: "Chưa có dự đoán",
    emptyText: "Nhập chỉ số và chạy mô hình để xem kết quả.",
    scoreLabel: "Điểm xác suất của mô hình",
    badgeHigh: "Đạt ngưỡng mô hình",
    badgeLow: "Dưới ngưỡng mô hình",
    scaleLabel: "Điểm {score}, ngưỡng {threshold}",
    thresholdLabel: "Ngưỡng {threshold}",
    imputed: "Đã điền {count} chỉ số thiếu ({fields}) bằng KNNImputer (k=5), dựa trên các mẫu gần nhất trong tập huấn luyện.",
    complete: "Cả 8 chỉ số đều có số liệu đầu vào.",
    referenceHeading: "Đối chiếu với tập huấn luyện",
    referenceSubtitle: "Radar thể hiện phân vị của các chỉ số đã nhập",
    referenceEmpty: "Biểu đồ xuất hiện sau khi chạy dự đoán.",
    radarLabel: "Biểu đồ radar phân vị, số liệu chi tiết ở bảng bên dưới",
    radarFallback: "Phân vị của mỗi chỉ số được ghi trong bảng bên dưới.",
    legendLabel: "Chú giải",
    legendWithin: "Trong khoảng P5–P95",
    legendOutside: "Ngoài khoảng P5–P95",
    tableLabel: "Bảng đối chiếu phân vị",
    columnFeature: "Chỉ số",
    columnValue: "Giá trị",
    columnPercentile: "Phân vị",
    below: "Dưới",
    above: "Trên",
    referenceNote: "P5–P95 là khoảng phân vị từ dữ liệu huấn luyện. Radar sẽ để trống các chỉ số không được nhập.",
    running: "Đang chạy dự đoán.",
    announced: "Đã có kết quả. Điểm mô hình {score}. {badge}.",
    apiFailed: "Không kết nối được với API. Kiểm tra backend và tải lại trang.",
    serverFailed: "Máy chủ chưa xử lý được yêu cầu. Hãy thử lại.",
    needObservation: "Nhập ít nhất một chỉ số hợp lệ để chạy dự đoán.",
    features: {
      Glucose: { label: "Đường huyết sau 2 giờ", name: "Đường huyết" },
      BloodPressure: { label: "Huyết áp tâm trương", name: "Huyết áp tâm trương", axis: "Huyết áp" },
      BMI: { label: "Chỉ số BMI", name: "BMI" },
      Age: { label: "Tuổi", name: "Tuổi", unit: "năm" },
      Insulin: { label: "Insulin sau 2 giờ", name: "Insulin" },
      SkinThickness: { label: "Nếp gấp da cơ tam đầu", name: "Nếp gấp da" },
      Pregnancies: { label: "Số lần mang thai", name: "Số lần mang thai", axis: "Lần mang thai", unit: "lần" },
      DiabetesPedigreeFunction: { label: "Điểm tiền sử gia đình", name: "Điểm tiền sử gia đình", axis: "Tiền sử GĐ" },
    },
  },
  en: {
    locale: "en-US",
    title: "Diabetes risk screening | Pima",
    skipLink: "Skip to the measurement form",
    brandLabel: "Pima, home",
    navLabel: "Navigation",
    navInputs: "Inputs",
    navResult: "Result",
    languageLabel: "Language",
    eyebrow: "Pima Indians Diabetes model",
    pageTitle: "Diabetes risk screening",
    intro: "Enter the measurements to see the model's score and compare them with the training data distribution.",
    inputHeading: "Measurements",
    loadSample: "Fill sample",
    modelLabel: "Prediction model",
    loadingModels: "Loading models…",
    modelsFailed: "Could not load models",
    placeholder: "Not entered",
    helpNote: "Use the 2-hour plasma glucose from an oral glucose tolerance test (OGTT).",
    submit: "Run prediction",
    submitBusy: "Predicting…",
    reset: "Clear",
    resultHeading: "Screening result",
    resultHint: "Score and decision threshold from the checkpoint.",
    print: "Print / save PDF",
    emptyTitle: "No prediction yet",
    emptyText: "Enter measurements and run the model to see the result.",
    scoreLabel: "Model probability score",
    badgeHigh: "At or above model threshold",
    badgeLow: "Below model threshold",
    scaleLabel: "Score {score}, threshold {threshold}",
    thresholdLabel: "Threshold {threshold}",
    imputed: "Filled {count} missing measurement(s) ({fields}) with KNNImputer (k=5), using the nearest samples in the training set.",
    complete: "All 8 measurements have input values.",
    referenceHeading: "Comparison with the training set",
    referenceSubtitle: "The radar shows the percentile of each entered measurement",
    referenceEmpty: "The chart appears after you run a prediction.",
    radarLabel: "Percentile radar chart; detailed values are in the table below",
    radarFallback: "The percentile of each measurement is listed in the table below.",
    legendLabel: "Legend",
    legendWithin: "Within P5–P95",
    legendOutside: "Outside P5–P95",
    tableLabel: "Percentile comparison table",
    columnFeature: "Measurement",
    columnValue: "Value",
    columnPercentile: "Percentile",
    below: "Below",
    above: "Above",
    referenceNote: "P5–P95 is the percentile range of the training data. The radar leaves measurements you did not enter blank.",
    running: "Running prediction.",
    announced: "Result ready. Model score {score}. {badge}.",
    apiFailed: "Could not connect to the API. Check the backend and reload the page.",
    serverFailed: "The server could not process the request. Please try again.",
    needObservation: "Enter at least one valid measurement to run a prediction.",
    features: {
      Glucose: { label: "2-hour plasma glucose", name: "Glucose" },
      BloodPressure: { label: "Diastolic blood pressure", name: "Diastolic blood pressure", axis: "Blood pressure" },
      BMI: { label: "Body mass index (BMI)", name: "BMI" },
      Age: { label: "Age", name: "Age", unit: "years" },
      Insulin: { label: "2-hour serum insulin", name: "Insulin" },
      SkinThickness: { label: "Triceps skinfold thickness", name: "Skinfold" },
      Pregnancies: { label: "Number of pregnancies", name: "Pregnancies", unit: "times" },
      DiabetesPedigreeFunction: { label: "Diabetes pedigree function", name: "Pedigree function", axis: "Pedigree" },
    },
  },
};
const LANGUAGE_KEY = "pima-language";

let language = "vi";
let text = strings.vi;
let percent;
let number;
let rank;
let modelsReady = false;
let activeRequest = null;
let shownResult = null;
let shownError = null;

function t(key, values = {}) {
  return text[key].replace(/\{(\w+)\}/g, (_match, name) => values[name]);
}

function featureText(key) {
  return text.features[key];
}

function unitOf({ key, unit }) {
  return featureText(key).unit ?? unit;
}

function savedLanguage() {
  try {
    const saved = localStorage.getItem(LANGUAGE_KEY);
    return saved in strings ? saved : "vi";
  } catch {
    return "vi";
  }
}

function setLanguage(next) {
  language = next;
  text = strings[next];
  try {
    localStorage.setItem(LANGUAGE_KEY, next);
  } catch {
    // Without storage the page keeps working; the choice just is not remembered.
  }

  document.documentElement.lang = next;
  for (const element of document.querySelectorAll("[data-i18n]")) {
    element.textContent = text[element.dataset.i18n];
  }
  for (const element of document.querySelectorAll("[data-i18n-label]")) {
    element.setAttribute("aria-label", text[element.dataset.i18nLabel]);
  }
  for (const feature of features) {
    document.querySelector(`label[for="${feature.key}"]`).textContent = featureText(feature.key).label;
    document.getElementById(feature.key).placeholder = text.placeholder;
    const unit = document.getElementById(feature.key + "-unit");
    if (unit) unit.textContent = unitOf(feature);
  }
  for (const button of languageButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.language === next));
  }

  percent = new Intl.NumberFormat(text.locale, { style: "percent", maximumFractionDigits: 1 });
  number = new Intl.NumberFormat(text.locale, { maximumFractionDigits: 3 });
  rank = new Intl.NumberFormat(text.locale, { maximumFractionDigits: 1 });

  setBusy(activeRequest !== null);
  showError(shownError);
  announcements.textContent = "";
  if (shownResult) {
    renderResult(shownResult);
  } else {
    document.querySelector("#result-model-label").textContent = text.resultHint;
  }
}

function setBusy(busy) {
  submit.disabled = busy || !modelsReady;
  submitLabel.textContent = busy ? text.submitBusy : text.submit;
  form.setAttribute("aria-busy", String(busy));
}

// error is a key of strings, a { message } object from the server, or null to clear.
// Server messages arrive in the language that was active when the request was sent.
function showError(error = null) {
  shownError = error;
  formError.textContent = error === null ? "" : typeof error === "string" ? text[error] : error.message;
  formError.hidden = error === null;
}

async function api(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: { ...options.headers, "Accept-Language": language },
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok || !payload) {
    throw Object.assign(new Error("API request failed"), { serverMessage: payload?.error });
  }
  return payload;
}

async function loadModels() {
  try {
    const { models, default_model: defaultModel } = await api("/api/models");
    modelSelect.replaceChildren(...models.map(({ id, label }) => new Option(
      label, id, id === defaultModel, id === defaultModel,
    )));
    modelSelect.disabled = false;
    modelsReady = true;
    setBusy(false);
  } catch {
    const failed = new Option(text.modelsFailed);
    failed.dataset.i18n = "modelsFailed";
    modelSelect.replaceChildren(failed);
    showError("apiFailed");
  }
}

function showReport(visible) {
  document.querySelector("#result-empty").hidden = visible;
  document.querySelector("#result-data").hidden = !visible;
  document.querySelector("#reference-empty").hidden = visible;
  document.querySelector("#reference-data").hidden = !visible;
  reportButton.hidden = !visible;
}

function clearReport() {
  if (activeRequest) {
    activeRequest.abort();
    activeRequest = null;
  }
  setBusy(false);
  if (modelsReady) showError();
  shownResult = null;
  showReport(false);
  document.querySelector("#result-model-label").textContent = text.resultHint;
  announcements.textContent = "";
}

function renderResult(result) {
  const scoreText = percent.format(result.probability);
  const thresholdText = percent.format(result.threshold);
  document.querySelector("#result-model-label").textContent = result.display_name;
  document.querySelector("#score").textContent = scoreText;

  const badge = document.querySelector("#risk-badge");
  badge.textContent = result.high_risk ? text.badgeHigh : text.badgeLow;
  badge.classList.toggle("is-high", result.high_risk);

  const scale = document.querySelector("#risk-scale");
  scale.style.setProperty("--score-position", String(result.probability * 100) + "%");
  scale.style.setProperty("--threshold-position", String(result.threshold * 100) + "%");
  scale.setAttribute("aria-label", t("scaleLabel", { score: scoreText, threshold: thresholdText }));
  document.querySelector("#threshold-label").textContent = t("thresholdLabel", { threshold: thresholdText });

  const missing = result.imputed_fields.map((key) => text.features[key]?.name ?? key);
  document.querySelector("#missing-summary").textContent = missing.length
    ? t("imputed", { count: missing.length, fields: missing.join(", ") })
    : text.complete;

  renderTable(result.reference);
  showReport(true);
  drawRadar();
  return { scoreText, badgeText: badge.textContent };
}

function showResult(result) {
  shownResult = result;
  const { scoreText, badgeText } = renderResult(result);
  announcements.textContent = t("announced", { score: scoreText, badge: badgeText });
  if (window.matchMedia("(max-width: 920px)").matches) {
    document.querySelector("#result-heading").focus();
  }
}

function renderTable(reference) {
  const entries = new Map(reference.map((entry) => [entry.feature, entry]));
  const rows = features.filter(({ key }) => entries.has(key)).map((feature) => {
    const entry = entries.get(feature.key);
    const unit = unitOf(feature);
    const row = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = featureText(feature.key).name;

    const value = document.createElement("td");
    value.textContent = number.format(entry.value) + (unit ? " " + unit : "");
    const percentile = document.createElement("td");
    percentile.textContent = "P" + rank.format(entry.percentile);
    const range = document.createElement("td");
    range.textContent = number.format(entry.lower) + "–" + number.format(entry.upper);
    if (entry.status !== "within") {
      percentile.classList.add("percentile-outside");
      range.textContent += " · " + (entry.status === "below" ? text.below : text.above);
    }
    row.append(label, value, percentile, range);
    return row;
  });
  document.querySelector("#reference-rows").replaceChildren(...rows);
}

function drawRadar() {
  if (!shownResult) return;

  const width = radar.clientWidth;
  const height = radar.clientHeight;
  if (!width || !height) return;

  const pixelRatio = window.devicePixelRatio || 1;
  radar.width = Math.round(width * pixelRatio);
  radar.height = Math.round(height * pixelRatio);
  const context = radar.getContext("2d");
  if (!context) return;
  context.scale(pixelRatio, pixelRatio);
  context.font = "600 11px Segoe UI, system-ui, sans-serif";

  const angleOf = (index) => index * 2 * Math.PI / features.length - Math.PI / 2;
  const labels = features.map(({ key }) => featureText(key).axis ?? featureText(key).name);
  // Largest radius that keeps every axis label inside the canvas; label lengths differ by language.
  const labelFits = labels.map((label, index) => {
    const reach = Math.abs(Math.cos(angleOf(index)));
    return reach < 0.01 ? Infinity : (width / 2 - context.measureText(label).width - 4) / reach - 9;
  });
  const radius = Math.max(20, Math.min(height / 2 - 30, ...labelFits));
  const center = { x: width / 2, y: height / 2 };
  const values = new Map(shownResult.reference.map((entry) => [entry.feature, entry]));

  function point(index, percentOfRadius) {
    const angle = angleOf(index);
    return {
      x: center.x + Math.cos(angle) * radius * percentOfRadius,
      y: center.y + Math.sin(angle) * radius * percentOfRadius,
    };
  }

  function path(points, close = false) {
    context.beginPath();
    context.moveTo(points[0].x, points[0].y);
    for (const next of points.slice(1)) context.lineTo(next.x, next.y);
    if (close) context.closePath();
  }

  context.strokeStyle = "#d2e2e3";
  context.lineWidth = 1;
  for (const ring of [0.25, 0.5, 0.75, 1]) {
    path(features.map((_feature, index) => point(index, ring)), true);
    context.stroke();
  }
  for (const [index] of features.entries()) {
    path([center, point(index, 1)]);
    context.stroke();
  }

  context.fillStyle = "#35545b";
  context.textBaseline = "middle";

  for (const [index, label] of labels.entries()) {
    const endpoint = point(index, 1 + 9 / radius);
    const dx = endpoint.x - center.x;
    context.textAlign = Math.abs(dx) < 3 ? "center" : dx < 0 ? "right" : "left";
    const y = endpoint.y + (index === 0 ? -3 : index === 4 ? 3 : 0);
    context.fillText(label, endpoint.x, y);
  }

  const points = features.map(({ key }, index) => {
    const entry = values.get(key);
    if (!entry) return null;
    const position = Math.min(100, Math.max(0, entry.percentile)) / 100;
    return { ...point(index, position), status: entry.status };
  });

  context.strokeStyle = "#0a7a6d";
  context.lineWidth = 2;
  if (points.every(Boolean)) {
    path(points, true);
    context.fillStyle = "#22988930";
    context.fill();
    context.stroke();
  } else {
    for (const [index, current] of points.entries()) {
      const next = points[(index + 1) % points.length];
      if (!current || !next) continue;
      path([current, next]);
      context.stroke();
    }
  }

  for (const item of points.filter(Boolean)) {
    context.beginPath();
    context.arc(item.x, item.y, 4, 0, 2 * Math.PI);
    context.fillStyle = item.status === "within" ? "#087469" : "#a44c22";
    context.fill();
    context.strokeStyle = "#fff";
    context.lineWidth = 1.4;
    context.stroke();
  }
}

form.addEventListener("input", clearReport);
form.addEventListener("reset", clearReport);
document.querySelector("#load-sample").addEventListener("click", () => {
  clearReport();
  for (const { key } of features) document.getElementById(key).value = sample[key] ?? "";
});
reportButton.addEventListener("click", () => window.print());
for (const button of languageButtons) {
  button.addEventListener("click", () => {
    if (button.dataset.language !== language) setLanguage(button.dataset.language);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!modelsReady || activeRequest) return;

  clearReport();
  const measurements = {};
  for (const { key } of features) {
    const value = document.getElementById(key).valueAsNumber;
    if (Number.isFinite(value)) measurements[key] = value;
  }
  const hasObservation = features.some(({ key, zeroMissing }) =>
    key in measurements && (!zeroMissing || measurements[key] !== 0),
  );
  if (!hasObservation) {
    showError("needObservation");
    return;
  }

  const request = new AbortController();
  activeRequest = request;
  setBusy(true);
  announcements.textContent = text.running;

  try {
    const result = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: modelSelect.value, measurements }),
      signal: request.signal,
    });
    if (activeRequest === request) showResult(result);
  } catch (error) {
    if (activeRequest === request) {
      announcements.textContent = "";
      showError(error.serverMessage ? { message: error.serverMessage } : "serverFailed");
    }
  } finally {
    if (activeRequest === request) {
      activeRequest = null;
      setBusy(false);
    }
  }
});

setLanguage(savedLanguage());
new ResizeObserver(drawRadar).observe(radar);
window.addEventListener("beforeprint", drawRadar);
loadModels();
