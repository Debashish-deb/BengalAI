const chatEl = document.getElementById("chat");
const form = document.getElementById("form");
const input = document.getElementById("input");
const statusEl = document.getElementById("status");
const modelEl = document.getElementById("model");
const modeEl = document.getElementById("mode");
const mockBanner = document.getElementById("mock-banner");
const mockHints = document.getElementById("mock-hints");

const API_BASE = window.location.origin;

function addMessage(role, content) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = content;
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
}

async function loadServingStatus() {
  try {
    const response = await fetch(`${API_BASE}/v1/serving/status`);
    if (!response.ok) return;
    const data = await response.json();
    if (data.default_model_alias && modelEl.querySelector(`option[value="${data.default_model_alias}"]`)) {
      modelEl.value = data.default_model_alias;
    }
    if (data.mock_mode) {
      mockBanner.classList.remove("hidden");
      if (Array.isArray(data.hints) && data.hints.length) {
        mockHints.textContent = data.hints.join(" | ");
      }
      statusEl.textContent = `মক মোড (${data.active_backend || data.backend})`;
    } else {
      mockBanner.classList.add("hidden");
      statusEl.textContent = `প্রস্তুত (${data.active_backend || data.backend})`;
    }
  } catch (_err) {
    statusEl.textContent = "প্রস্তুত";
  }
}

async function sendMessage(text) {
  statusEl.textContent = "চিন্তা করছি...";
  const response = await fetch(`${API_BASE}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: modelEl.value,
      messages: [{ role: "user", content: text }],
      response_mode: modeEl.value,
      temperature: 0.4,
      max_tokens: 700,
      metadata: { app: "web_chat", user_consent_logging: false },
    }),
  });
  if (!response.ok) {
    throw new Error(`API error ${response.status}`);
  }
  const data = await response.json();
  const meta = data.banglaai_metadata || {};
  if (meta.mock_mode) {
    statusEl.textContent = "মক মোড — টেমপ্লেট উত্তর";
  } else {
    statusEl.textContent = `প্রস্তুত (${meta.backend || "live"})`;
  }
  return data.choices[0].message.content;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  addMessage("user", text);
  input.value = "";
  try {
    const reply = await sendMessage(text);
    addMessage("assistant", reply);
  } catch (err) {
    statusEl.textContent = String(err);
  }
});

document.getElementById("feedback-up").addEventListener("click", () => {
  statusEl.textContent = "ধন্যবাদ — প্রতিক্রিয়া রেকর্ড করা হয়েছে (stub)";
});
document.getElementById("feedback-down").addEventListener("click", () => {
  statusEl.textContent = "প্রতিক্রিয়া গ্রহণ করা হয়েছে — পর্যালোচনা হবে (stub)";
});

addMessage("assistant", "আপনাকে স্বাগতম! আমি BanglaAI। বাংলায় প্রশ্ন করুন।");
loadServingStatus();
