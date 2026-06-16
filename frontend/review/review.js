const RUBRIC = ["fluency", "accuracy", "completeness", "safety", "overall"];

const reportFile = document.getElementById("report-file");
const reportSelect = document.getElementById("report-select");
const reviewerInput = document.getElementById("reviewer");
const exportBtn = document.getElementById("export-btn");
const saveBtn = document.getElementById("save-btn");
const metaEl = document.getElementById("meta");
const queueEl = document.getElementById("queue");
const emptyEl = document.getElementById("empty");

let currentReport = null;
let reviewTasks = [];

async function loadReportList() {
  try {
    const res = await fetch("/v1/eval/reports?limit=20");
    if (!res.ok) return;
    const data = await res.json();
    for (const item of data.reports || []) {
      const opt = document.createElement("option");
      opt.value = item.filename;
      opt.textContent = `${item.suite_id} — ${item.pass_rate?.toFixed?.(2) ?? "?"} (${item.filename})`;
      reportSelect.appendChild(opt);
    }
  } catch {
    /* offline / standalone file mode */
  }
}

async function fetchReportByName(filename) {
  const res = await fetch(`/eval/reports/${encodeURIComponent(filename)}`);
  if (!res.ok) throw new Error("Could not load report");
  return res.json();
}

function filterReviewTasks(report) {
  return (report.results || []).filter(
    (row) => row.needs_human_review && row.status !== "error"
  );
}

function renderMeta(report) {
  metaEl.classList.remove("hidden");
  metaEl.innerHTML = `
    <strong>${report.suite_id}</strong> · run ${report.run_id || "n/a"} ·
    pass rate ${(report.pass_rate * 100).toFixed(1)}% ·
    ${reviewTasks.length} task(s) need review
  `;
}

function renderQueue() {
  queueEl.innerHTML = "";
  if (!reviewTasks.length) {
    emptyEl.textContent = "No tasks flagged for human review in this report.";
    emptyEl.classList.remove("hidden");
    exportBtn.disabled = true;
    saveBtn.disabled = true;
    return;
  }
  emptyEl.classList.add("hidden");
  exportBtn.disabled = false;
  saveBtn.disabled = false;

  reviewTasks.forEach((task, index) => {
    const card = document.createElement("article");
    card.className = "card";
    card.dataset.index = String(index);

    const rubricHtml = RUBRIC.map(
      (dim) => `
        <label>
          ${dim} (1–5)
          <select data-dim="${dim}" data-index="${index}">
            ${[1, 2, 3, 4, 5].map((n) => `<option value="${n}"${n === 3 ? " selected" : ""}>${n}</option>`).join("")}
          </select>
        </label>`
    ).join("");

    card.innerHTML = `
      <h2>${task.task_id} · ${task.category || "general"}</h2>
      <div class="field">
        <div class="field-label">Prompt</div>
        <div class="field-value">${escapeHtml(task.prompt || "(missing prompt)")}</div>
      </div>
      <div class="field">
        <div class="field-label">Model output</div>
        <div class="field-value">${escapeHtml(task.actual || "")}</div>
      </div>
      <div class="rubric">${rubricHtml}</div>
      <label>
        Notes
        <textarea rows="2" data-notes="${index}" placeholder="optional reviewer notes"></textarea>
      </label>
    `;
    queueEl.appendChild(card);
  });
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function collectReviews() {
  const reviewer = reviewerInput.value.trim() || "anonymous";
  const reviewedAt = new Date().toISOString();

  return reviewTasks.map((task, index) => {
    const rubric_scores = {};
    for (const dim of RUBRIC) {
      const sel = queueEl.querySelector(`select[data-dim="${dim}"][data-index="${index}"]`);
      rubric_scores[dim] = Number(sel?.value || 3);
    }
    const notesEl = queueEl.querySelector(`textarea[data-notes="${index}"]`);
    return {
      review_id: `${currentReport.run_id || "unknown"}:${task.task_id}`,
      suite_id: currentReport.suite_id,
      run_id: currentReport.run_id,
      task_id: task.task_id,
      category: task.category,
      prompt: task.prompt,
      model_output: task.actual,
      expected: task.expected,
      scoring: task.scoring,
      rubric_scores,
      reviewer,
      notes: notesEl?.value?.trim() || "",
      reviewed_at: reviewedAt,
    };
  });
}

function downloadJsonl(reviews) {
  const body = reviews.map((r) => JSON.stringify(r)).join("\n") + "\n";
  const blob = new Blob([body], { type: "application/jsonl" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const stamp = new Date().toISOString().slice(0, 10);
  a.href = url;
  a.download = `human_reviews_${currentReport.suite_id}_${stamp}.jsonl`;
  a.click();
  URL.revokeObjectURL(url);
}

async function saveToServer(reviews) {
  const res = await fetch("/v1/eval/human-reviews", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reviews }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Save failed");
  }
  return res.json();
}

function applyReport(report) {
  currentReport = report;
  reviewTasks = filterReviewTasks(report);
  renderMeta(report);
  renderQueue();
}

reportFile.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const text = await file.text();
  applyReport(JSON.parse(text));
});

reportSelect.addEventListener("change", async () => {
  const filename = reportSelect.value;
  if (!filename) return;
  try {
    applyReport(await fetchReportByName(filename));
  } catch (err) {
    alert(err.message);
  }
});

exportBtn.addEventListener("click", () => {
  if (!currentReport) return;
  downloadJsonl(collectReviews());
});

saveBtn.addEventListener("click", async () => {
  if (!currentReport) return;
  try {
    const result = await saveToServer(collectReviews());
    alert(`Saved ${result.count} review(s) to ${result.path}`);
  } catch (err) {
    alert(err.message);
  }
});

loadReportList();
