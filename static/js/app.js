/**
 * Odisha Tourism AI Guide Frontend Application
 * Handles chat messaging, sliding-window conversation history,
 * retrieval inspection drawer, and PDF dry-run evaluation.
 */

// Conversation history and client location in memory
let chatHistory = [];
let lastEvaluatedQuery = "";
let userLocation = null; // { lat: number, lon: number }

document.addEventListener("DOMContentLoaded", () => {
  fetchStats();
  setupTextareaAutoResize();
  requestUserLocation();
  refreshAuthStatus();
});

// Request browser geolocation once on startup and reverse-geocode origin city
function requestUserLocation() {
  if ("geolocation" in navigator) {
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        userLocation = {
          lat: pos.coords.latitude,
          lon: pos.coords.longitude
        };
        console.log("Client live location acquired:", userLocation);
        try {
          const r = await fetch(`/api/places/reverse-geocode?lat=${userLocation.lat}&lon=${userLocation.lon}`);
          if (r.ok) {
            const g = await r.json();
            const originInput = document.getElementById("intakeOrigin");
            if (g.city && originInput && !originInput.value.trim()) {
              originInput.value = g.city;
              originInput.title = `Auto-detected via GPS: ${g.display_name || g.city}`;
            }
          }
        } catch (err) {
          console.log("Reverse geocode skipped:", err.message);
        }
      },
      (err) => {
        console.log("Geolocation not granted or unavailable, defaulting distance to State Capital (Bhubaneswar):", err.message);
      },
      { timeout: 8000, maximumAge: 600000 }
    );
  }
}

// Lightweight Session Auth Popup Modal (PostgreSQL / SQLite HttpOnly cookie)
let currentUserAuthenticated = false;
let currentUserRole = "guest";
let authModalMode = "login";
let authPromptShownAfterChat = false;
let pendingAfterAuthCallback = null;

function applyRoleVisibility() {
  const isAdmin = currentUserAuthenticated && currentUserRole === "admin";
  document.querySelectorAll(".admin-only").forEach((el) => {
    el.style.display = isAdmin ? "" : "none";
  });
}

async function refreshAuthStatus() {
  const btn = document.getElementById("authStatusBtn");
  try {
    const res = await fetch("/api/auth/me");
    if (!res.ok) return;
    const data = await res.json();
    currentUserAuthenticated = Boolean(data.authenticated && data.user);
    currentUserRole = currentUserAuthenticated ? (data.user.role || "user") : "guest";
    applyRoleVisibility();
    if (currentUserRole === "admin") {
      fetchStats();
    }
    if (!btn) return;
    if (currentUserAuthenticated) {
      const roleTag = currentUserRole === "admin" ? " [Admin]" : "";
      btn.innerText = `✅ ${data.user.name}${roleTag} (Logout)`;
      btn.dataset.loggedIn = "1";
    } else {
      btn.innerText = "👤 Sign In";
      btn.dataset.loggedIn = "0";
    }
  } catch (e) {}
}

function setAuthMode(mode) {
  authModalMode = mode;
  const nameInput = document.getElementById("authNameInput");
  const submitBtn = document.getElementById("authSubmitBtn");
  const tabLogin = document.getElementById("authTabLogin");
  const tabReg = document.getElementById("authTabRegister");
  const errBox = document.getElementById("authModalError");
  if (errBox) errBox.style.display = "none";

  if (mode === "register") {
    if (nameInput) { nameInput.style.display = "block"; nameInput.required = true; }
    if (submitBtn) submitBtn.innerText = "Create Account";
    if (tabReg) { tabReg.style.background = "#0F283C"; tabReg.style.color = "#F4D06F"; tabReg.style.borderColor = "#0F283C"; }
    if (tabLogin) { tabLogin.style.background = "#FFF"; tabLogin.style.color = "#0F283C"; tabLogin.style.borderColor = "#D9CEBE"; }
  } else {
    if (nameInput) { nameInput.style.display = "none"; nameInput.required = false; }
    if (submitBtn) submitBtn.innerText = "Sign In";
    if (tabLogin) { tabLogin.style.background = "#0F283C"; tabLogin.style.color = "#F4D06F"; tabLogin.style.borderColor = "#0F283C"; }
    if (tabReg) { tabReg.style.background = "#FFF"; tabReg.style.color = "#0F283C"; tabReg.style.borderColor = "#D9CEBE"; }
  }
}

function openAuthModal(reason, onSuccessCallback, allowGuestLabel) {
  const modal = document.getElementById("authModal");
  const backdrop = document.getElementById("authModalBackdrop");
  const reasonEl = document.getElementById("authModalReason");
  const cancelBtn = document.getElementById("authCancelBtn");
  const errBox = document.getElementById("authModalError");
  if (!modal || !backdrop) return;
  if (reasonEl && reason) reasonEl.innerText = reason;
  if (cancelBtn) cancelBtn.innerText = allowGuestLabel || "Continue as Guest";
  if (errBox) errBox.style.display = "none";
  pendingAfterAuthCallback = typeof onSuccessCallback === "function" ? onSuccessCallback : null;
  setAuthMode("login");
  modal.style.display = "block";
  backdrop.style.display = "block";
  setTimeout(() => document.getElementById("authEmailInput")?.focus(), 50);
}

// My Bookings Popup Modal (reads persisted DB ledger from GET /api/bookings)
async function openMyBookingsModal() {
  const modal = document.getElementById("myBookingsModal");
  const backdrop = document.getElementById("myBookingsBackdrop");
  const body = document.getElementById("myBookingsBody");
  const subtitle = document.getElementById("myBookingsSubtitle");
  if (!modal || !backdrop || !body) return;

  modal.style.display = "flex";
  backdrop.style.display = "block";
  body.innerHTML = `<div style="text-align:center; padding:24px; color:#666;">Loading saved bookings...</div>`;

  try {
    const res = await fetch("/api/bookings?limit=30");
    if (!res.ok) {
      body.innerHTML = `<div style="color:#B71C1C; padding:12px;">Unable to load bookings.</div>`;
      return;
    }
    const data = await res.json();
    const list = data.bookings || [];
    if (subtitle) {
      subtitle.innerText = `Database: ${(data.db_backend || "sqlite").toUpperCase()} • ${list.length} record${list.length === 1 ? "" : "s"}`;
    }
    if (list.length === 0) {
      body.innerHTML = `<div style="text-align:center; padding:28px; color:#666;">No bookings saved yet. Plan a trip and click <strong>Review &amp; Confirm</strong> to save one.</div>`;
      return;
    }
    body.innerHTML = `<div style="display:flex; flex-direction:column; gap:10px;">` + list.map(b => {
      const status = (b.status || "pending").toLowerCase();
      const bg = status === "confirmed" ? "#E8F5E9" : (status === "expired" ? "#ECEFF1" : "#FFF8E1");
      const fg = status === "confirmed" ? "#1B5E20" : (status === "expired" ? "#546E7A" : "#8D6E00");
      const icon = b.booking_type === "hotel" ? "🏨" : (b.booking_type === "flight" ? "✈️" : "🚆");
      const ts = (b.confirmed_at || b.created_at || "").replace("T", " ").slice(0, 19);
      return `
        <div style="background:#FFFFFF; border:1px solid #E2D9CC; border-radius:10px; padding:12px 14px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
            <strong style="font-size:0.88rem; color:#0F283C;">${icon} ${escapeHtml(b.provider_name)}</strong>
            <span style="background:${bg}; color:${fg}; font-size:0.68rem; font-weight:800; padding:2px 8px; border-radius:10px; text-transform:uppercase;">${escapeHtml(status)}</span>
          </div>
          <div style="font-size:0.78rem; color:#555; margin-top:4px;">${escapeHtml(b.item_summary)} &bull; <strong>₹${Number(b.total_inr || 0).toLocaleString("en-IN")} INR</strong></div>
          <div style="font-size:0.7rem; color:#7F8C8D; margin-top:4px;">ID: <code>${escapeHtml(b.confirmation_id)}</code> &bull; ${escapeHtml(ts)} UTC</div>
        </div>
      `;
    }).join("") + `</div>`;
  } catch (err) {
    body.innerHTML = `<div style="color:#B71C1C; padding:12px;">Network error loading bookings.</div>`;
  }
}

function closeMyBookingsModal() {
  const modal = document.getElementById("myBookingsModal");
  const backdrop = document.getElementById("myBookingsBackdrop");
  if (modal) modal.style.display = "none";
  if (backdrop) backdrop.style.display = "none";
}

function closeAuthModal() {
  const modal = document.getElementById("authModal");
  const backdrop = document.getElementById("authModalBackdrop");
  if (modal) modal.style.display = "none";
  if (backdrop) backdrop.style.display = "none";
  pendingAfterAuthCallback = null;
}

async function openAuthPrompt() {
  const btn = document.getElementById("authStatusBtn");
  if (btn && btn.dataset.loggedIn === "1") {
    await fetch("/api/auth/logout", { method: "POST" });
    await refreshAuthStatus();
    return;
  }
  openAuthModal("Save your itineraries and track bookings securely.", null, "Continue as Guest");
}

async function submitAuthModal(e) {
  e.preventDefault();
  const email = (document.getElementById("authEmailInput")?.value || "").trim();
  const password = document.getElementById("authPasswordInput")?.value || "";
  const name = (document.getElementById("authNameInput")?.value || "").trim();
  const errBox = document.getElementById("authModalError");
  const endpoint = authModalMode === "register" ? "/api/auth/register" : "/api/auth/login";
  const body = authModalMode === "register" ? { email, name, password } : { email, password };

  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (errBox) {
        errBox.innerText = data.detail || "Authentication failed.";
        errBox.style.display = "block";
      }
      return;
    }
    await refreshAuthStatus();
    const cb = pendingAfterAuthCallback;
    closeAuthModal();
    if (cb) cb();
  } catch (err) {
    if (errBox) {
      errBox.innerText = "Network error during sign in.";
      errBox.style.display = "block";
    }
  }
}

// Fetch Knowledge Base Stats
async function fetchStats() {
  try {
    const res = await fetch("/api/stats");
    if (!res.ok) return;
    const data = await res.json();
    if (data.total_chunks !== undefined) {
      const chunksEl = document.getElementById("totalChunksVal");
      if (chunksEl) chunksEl.innerText = data.total_chunks;
    }
    if (data.total_tables !== undefined) {
      const tablesEl = document.getElementById("totalTablesVal");
      if (tablesEl) tablesEl.innerText = data.total_tables + "+";
    }
    if (data.model_in_use) {
      const modelEl = document.getElementById("modelName");
      if (modelEl) modelEl.innerText = data.model_in_use;
    }

    // Render all indexed documents dynamically with chunk counts
    const docsContainer = document.getElementById("activeDocsList");
    if (docsContainer) {
      if (data.document_details && data.document_details.length > 0) {
        docsContainer.innerHTML = data.document_details.map(doc => `
          <div class="document-tag" title="${escapeHtml(doc.name)} (${doc.chunks} chunks)" style="display:flex; justify-content:space-between; align-items:center;">
            <div style="display:flex; align-items:center; gap:6px; min-width:0; overflow:hidden;">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="flex-shrink:0;">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                <polyline points="14 2 14 8 20 8"></polyline>
              </svg>
              <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:0.75rem;">${escapeHtml(doc.name)}</span>
            </div>
            <span style="background:rgba(200, 150, 62, 0.25); color:#F4D06F; font-size:0.68rem; padding:1px 6px; border-radius:10px; font-weight:600; flex-shrink:0;">${doc.chunks}</span>
          </div>
        `).join("");
      } else if (data.documents && data.documents.length > 0) {
        docsContainer.innerHTML = data.documents.map(d => `
          <div class="document-tag">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
              <polyline points="14 2 14 8 20 8"></polyline>
            </svg>
            <span>${escapeHtml(d)}</span>
          </div>
        `).join("");
      }
    }
  } catch (err) {
    console.warn("Could not load stats:", err);
  }
}

// Alias loadStats to fetchStats to ensure compatibility
const loadStats = fetchStats;

// Auto-resizing textarea
function setupTextareaAutoResize() {
  const textarea = document.getElementById("userQueryInput");
  if (!textarea) return;

  const adjustHeight = () => {
    textarea.style.height = "24px";
    const newHeight = Math.min(textarea.scrollHeight, 130);
    textarea.style.height = Math.max(newHeight, 24) + "px";
    if (textarea.scrollHeight > 130) {
      textarea.style.overflowY = "auto";
    } else {
      textarea.style.overflowY = "hidden";
    }
  };

  textarea.addEventListener("input", adjustHeight);
}

function handleKey(e) {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    const chatForm = document.getElementById("chatForm");
    if (chatForm) {
      if (typeof chatForm.requestSubmit === "function") {
        chatForm.requestSubmit();
      } else {
        handleSend(e);
      }
    }
  }
}

function askPreset(questionText) {
  const input = document.getElementById("userQueryInput");
  if (!input) return;
  input.value = questionText;
  input.style.height = "24px";
  const newHeight = Math.min(input.scrollHeight, 130);
  input.style.height = Math.max(newHeight, 24) + "px";
  const chatForm = document.getElementById("chatForm");
  if (chatForm) {
    if (typeof chatForm.requestSubmit === "function") {
      chatForm.requestSubmit();
    } else {
      handleSend(new Event("submit"));
    }
  }
}

let editingHistoryIndex = null;

// Chat Submission Handler
async function handleSend(e) {
  if (e && e.preventDefault) e.preventDefault();
  const input = document.getElementById("userQueryInput");
  if (!input) return;
  let query = input.value.trim();
  if (!query) return;

  // Enrich trip-planning queries with Quick Intake Bar values if provided
  const intakeOrigin = (document.getElementById("intakeOrigin")?.value || "").trim();
  const intakeDays = (document.getElementById("intakeDays")?.value || "").trim();
  const intakeTravelers = (document.getElementById("intakeTravelers")?.value || "").trim();
  const intakeBudget = (document.getElementById("intakeBudget")?.value || "").trim();
  if (/\b(plan|trip|itinerary|tour|hotel|train|flight)\b/i.test(query)) {
    const extras = [];
    if (intakeOrigin && !/\bfrom\s+\w+/i.test(query)) extras.push(`from ${intakeOrigin}`);
    if (intakeDays && !/\b\d+\s*(?:day|days|night|nights)\b/i.test(query)) extras.push(`for ${intakeDays} days`);
    if (intakeTravelers && !/\b\d+\s*(?:adult|adults|person|people|traveler|travelers|pax)\b/i.test(query)) extras.push(`for ${intakeTravelers} adults`);
    if (intakeBudget && !/\b(?:under|below|within|budget)\s*(?:rs\.?|inr|₹)?\s*\d+/i.test(query)) extras.push(`under ${intakeBudget}`);
    if (extras.length > 0) query = `${query} ${extras.join(" ")}`;
  }

  if (editingHistoryIndex !== null) {
    chatHistory = chatHistory.slice(0, editingHistoryIndex);
    editingHistoryIndex = null;
  }

  // Clear input, reset height & hide welcome banner
  input.value = "";
  input.style.height = "24px";
  input.style.overflowY = "hidden";
  const hero = document.getElementById("welcomeHero");
  if (hero) hero.style.display = "none";

  lastEvaluatedQuery = query;

  // Render User Message
  appendUserMessage(query);

  // Render Loading Indicator
  const loadingRow = appendLoadingIndicator();
  scrollChatToBottom();

  const sendBtn = document.getElementById("sendBtn");
  sendBtn.disabled = true;

  try {
    const requestPayload = {
      query: query,
      history: chatHistory,
      top_k: 5,
      max_context_chars: 4000
    };
    if (userLocation && userLocation.lat && userLocation.lon) {
      requestPayload.user_lat = userLocation.lat;
      requestPayload.user_lon = userLocation.lon;
    }

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestPayload)
    });

    const data = await res.json();
    loadingRow.remove();

    if (!res.ok || data.error) {
      appendErrorMessage(data.message || data.error || "Failed to generate answer.");
      return;
    }

    // Append Assistant Answer
    appendAssistantMessage(data, query);

    // Update session conversation history
    chatHistory.push({ role: "user", content: query });
    chatHistory.push({ role: "assistant", content: data.answer });

    // Update Context Budget Badge
    if (data.budget) {
      const b = data.budget;
      document.getElementById("budgetDisplay").innerText = 
        `Context: ${b.packed_count} chunks (${b.total_chars} / ${b.budget_cap} chars)`;
    }

    // Show optional sign-in popup once after first reply if guest
    if (!currentUserAuthenticated && !authPromptShownAfterChat) {
      authPromptShownAfterChat = true;
      setTimeout(() => {
        if (!currentUserAuthenticated) {
          openAuthModal(
            "Sign in to save trips & track bookings (or continue as guest).",
            null,
            "Continue as Guest"
          );
        }
      }, 600);
    }

  } catch (err) {
    loadingRow.remove();
    appendErrorMessage("Network error: Could not connect to chatbot backend.");
  } finally {
    sendBtn.disabled = false;
    input.focus();
    scrollChatToBottom();
  }
}

// Copy & Edit helpers for chat messages (uses in-memory map so multi-line text never breaks onclick)
const _copyTextStore = {};
let _copySeq = 0;

function registerCopyText(text) {
  const id = `cp_${++_copySeq}`;
  _copyTextStore[id] = text || "";
  return id;
}

function _fallbackExecCopy(text, onDone) {
  const tmp = document.createElement("textarea");
  tmp.value = text;
  tmp.setAttribute("readonly", "");
  tmp.style.position = "fixed";
  tmp.style.left = "-9999px";
  document.body.appendChild(tmp);
  tmp.select();
  try {
    document.execCommand("copy");
  } catch (e) {}
  tmp.remove();
  onDone();
}

function copyStoredText(btn, copyId) {
  const text = _copyTextStore[copyId] || "";
  copyChatText(btn, text);
}

function copyChatText(btn, text) {
  const finishCopy = () => {
    const orig = btn.innerHTML;
    btn.innerHTML = "✅ Copied";
    setTimeout(() => { btn.innerHTML = orig; }, 1500);
  };
  if (navigator.clipboard && navigator.clipboard.writeText && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(finishCopy).catch(() => _fallbackExecCopy(text, finishCopy));
  } else {
    _fallbackExecCopy(text, finishCopy);
  }
}

function editUserQuery(text, historyIdx) {
  const input = document.getElementById("userQueryInput");
  if (!input) return;
  editingHistoryIndex = (typeof historyIdx === "number" && historyIdx >= 0) ? historyIdx : null;
  input.value = text;
  input.style.height = "24px";
  const newHeight = Math.min(input.scrollHeight, 130);
  input.style.height = Math.max(newHeight, 24) + "px";
  input.style.overflowY = input.scrollHeight > 130 ? "auto" : "hidden";
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
}

// Append User Bubble with Copy & Edit actions
function appendUserMessage(text) {
  const container = document.getElementById("chatContainer");
  const historyIdx = chatHistory.length;
  const row = document.createElement("div");
  row.className = "msg-row user-row";
  const copyId = registerCopyText(text);
  row.innerHTML = `
    <div class="avatar user-avatar">You</div>
    <div class="user-msg-wrap">
      <div class="msg-bubble">${escapeHtml(text)}</div>
      <div class="user-msg-actions">
        <button type="button" class="msg-action-btn" title="Copy prompt" onclick="copyStoredText(this, '${copyId}')">
          📋 Copy
        </button>
        <button type="button" class="msg-action-btn" title="Edit prompt" onclick="editUserQuery('${escapeForAttr(text)}', ${historyIdx})">
          ✏️ Edit
        </button>
      </div>
    </div>
  `;
  container.appendChild(row);
}

// Append Assistant Bubble with Citations and Inspect button
function appendAssistantMessage(data, originalQuery) {
  const container = document.getElementById("chatContainer");
  const row = document.createElement("div");
  row.className = "msg-row assistant-row";

  const formattedAnswer = renderMarkdown(data.answer);
  const sources = data.sources || [];
  const sourcesCount = sources.length;

  let citationsHtml = "";
  if (sourcesCount > 0) {
    const citationDetails = sources.map((s, idx) => {
      const meta = s.metadata || {};
      const preview = (s.text || "").slice(0, 160).replace(/\n/g, " ");
      return `
        <div style="margin-bottom:8px; border-bottom:1px solid #E5DFD4; padding-bottom:6px;">
          <strong>[Chunk ${idx+1}]</strong> Page: <em>${meta.page_numbers || 'N/A'}</em> | Section: <em>${meta.section_heading || 'General'}</em><br>
          <span style="color:#555;">"...${escapeHtml(preview)}..."</span>
        </div>
      `;
    }).join("");

    const isAdmin = currentUserAuthenticated && currentUserRole === "admin";
    const answerCopyId = registerCopyText(data.answer || "");
    citationsHtml = `
      <div class="msg-footer">
        <button class="badge-source" onclick="toggleCitations(this)">
          📚 ${sourcesCount} Source ${sourcesCount === 1 ? 'Chunk' : 'Chunks'} Citations ▼
        </button>
        ${isAdmin ? `<button class="btn-inspect-pill admin-only" onclick="openInspectorForQuery('${escapeForAttr(originalQuery)}')">
          🔍 Inspect Retrieval
        </button>` : ""}
        <button class="msg-action-btn" onclick="copyStoredText(this, '${answerCopyId}')">
          📋 Copy Answer
        </button>
      </div>
      <div class="citations-drawer">
        <h5 style="margin-bottom:6px; color:#8C2508; font-size:0.75rem; text-transform:uppercase;">Verified Context Sources:</h5>
        ${citationDetails}
      </div>
    `;
  } else {
    const isAdmin = currentUserAuthenticated && currentUserRole === "admin";
    const answerCopyId = registerCopyText(data.answer || "");
    citationsHtml = `
      <div class="msg-footer">
        ${isAdmin ? `<button class="btn-inspect-pill admin-only" onclick="openInspectorForQuery('${escapeForAttr(originalQuery)}')">
          🔍 Inspect Retrieval
        </button>` : ""}
        <button class="msg-action-btn" onclick="copyStoredText(this, '${answerCopyId}')">
          📋 Copy Answer
        </button>
      </div>
    `;
  }

  let weatherHtml = "";
  if (data.weather) {
    const w = data.weather;
    weatherHtml = `
      <div style="margin-top:12px; background:linear-gradient(135deg, #0F283C 0%, #1A3A52 100%); border:1px solid #C8963E; border-radius:10px; padding:12px 16px; color:#FAF7F2; box-shadow:0 4px 12px rgba(0,0,0,0.15);">
        <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid rgba(200,150,62,0.3); padding-bottom:8px; margin-bottom:10px;">
          <div style="display:flex; align-items:center; gap:10px;">
            <span style="font-size:1.8rem;">${escapeHtml(w.icon || "🌤️")}</span>
            <div>
              <div style="font-weight:700; font-size:0.95rem; color:#FAF7F2;">🌤️ Live Weather: ${escapeHtml(w.location)}</div>
              <div style="font-size:0.75rem; color:#C8963E; margin-top:2px;">${escapeHtml(w.condition)} &bull; Feels like ${w.feels_like}°C</div>
            </div>
          </div>
          <div style="text-align:right;">
            <div style="font-size:1.6rem; font-weight:800; color:#4ECCA3; line-height:1;">${w.temperature}°C</div>
            <div style="font-size:0.72rem; color:#A0B2C6; margin-top:3px;">Min ${w.temp_min}°C / Max ${w.temp_max}°C</div>
          </div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:0.76rem; color:#E0E6ED; background:rgba(255,255,255,0.06); padding:6px 12px; border-radius:6px;">
          <span>💧 Humidity: <strong>${w.humidity}%</strong></span>
          <span>💨 Wind: <strong>${w.wind_speed} km/h</strong></span>
          <span>🌧️ Rain: <strong>${w.precipitation} mm</strong></span>
        </div>
      </div>
    `;
  }

  let placesHtml = "";
  if (data.places && data.places.length > 0) {
    placesHtml = `
      <div style="margin-top:12px; display:flex; flex-direction:column; gap:10px;">
        ${data.places.map(p => {
          const originLabel = p.distance_origin || (p.is_user_location ? "You" : "BBSR");
          const distInfo = (p.distance_km !== undefined)
            ? (p.distance_km === 0 ? "At this location" : `🚗 ${p.distance_km} km (${p.travel_time || ''}) from ${originLabel}`)
            : (p.distance_from_bbsr_km !== undefined
              ? (p.distance_from_bbsr_km === 0 ? "Capital City" : `🚗 ${p.distance_from_bbsr_km} km (${p.travel_time_from_bbsr || ''}) from BBSR`)
              : "");
          const stationInfo = p.nearest_railway_station
            ? `🚆 Rail: ${escapeHtml(p.nearest_railway_station)} (${p.station_distance_km} km)`
            : "";

          return `
          <div style="background:#FAF7F2; border:1px solid #D9CEBE; border-left:4px solid #C8963E; border-radius:8px; overflow:hidden; display:flex; gap:12px; align-items:flex-start; padding:10px; box-shadow:0 2px 6px rgba(0,0,0,0.06);">
            <img src="${escapeHtml(p.image_url || ('/static/images/places/' + p.id + '.jpg'))}" alt="${escapeHtml(p.name)}" onerror="this.onerror=null; this.src='/static/images/places/' + ('${escapeHtml(p.id)}' || 'bhubaneswar') + '.jpg';" style="width:96px; height:88px; object-fit:cover; border-radius:6px; flex-shrink:0;">
            <div style="flex:1; min-width:0;">
              <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:4px; flex-wrap:wrap;">
                <div style="font-weight:700; color:#0F283C; font-size:0.9rem;">📍 ${escapeHtml(p.name)}</div>
                ${distInfo ? `<span style="font-size:0.7rem; background:#EBF2F7; color:#1C3D5A; padding:2px 6px; border-radius:4px; font-weight:600;">${distInfo}</span>` : ''}
              </div>
              <div style="font-size:0.74rem; color:#555; margin:3px 0 6px 0;">
                GPS: ${p.latitude.toFixed(4)}° N, ${p.longitude.toFixed(4)}° E &bull; ${escapeHtml(p.district)} District
                ${stationInfo ? ` &bull; <span style="color:#0F283C; font-weight:600;">${stationInfo}</span>` : ''}
              </div>
              <div style="display:flex; flex-wrap:wrap; gap:6px;">
                <a href="/places?place=${encodeURIComponent(p.id)}" target="_blank" style="background:#0F283C; color:#FAF7F2; font-size:0.7rem; padding:4px 8px; border-radius:4px; text-decoration:none; font-weight:600; display:inline-flex; align-items:center; gap:4px;">
                  🗺️ Map & Details
                </a>
                <a href="${escapeHtml(p.google_maps_url)}" target="_blank" style="background:#C8963E; color:#0F283C; font-size:0.7rem; padding:4px 8px; border-radius:4px; text-decoration:none; font-weight:700; display:inline-flex; align-items:center; gap:4px;">
                  📍 Directions
                </a>
                ${p.nearest_station_code ? `
                  <button onclick="openTrainConcierge('${escapeHtml(p.nearest_station_code)}', '${escapeHtml(p.name)}')" style="background:#102A43; color:#FAF7F2; font-size:0.7rem; padding:4px 8px; border-radius:4px; border:1px solid #738A9C; cursor:pointer; font-weight:600; display:inline-flex; align-items:center; gap:4px;">
                    🚆 Trains (${p.nearest_station_code})
                  </button>
                ` : ''}
                <button onclick="openHotelConcierge('${escapeHtml(p.id)}', '${escapeHtml(p.name)}')" style="background:#2D3748; color:#F4D06F; font-size:0.7rem; padding:4px 8px; border-radius:4px; border:1px solid #C8963E; cursor:pointer; font-weight:600; display:inline-flex; align-items:center; gap:4px;">
                  🏨 Stays & Rooms
                </button>
              </div>
            </div>
          </div>
          `;
        }).join('')}
      </div>
    `;
  }

  let agentBadgeHtml = "";
  if (data.agent_mode === "rag_hybrid_fresh") {
    agentBadgeHtml = `
      <div style="margin-bottom:8px; display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
        <span style="background:#E8F5E9; color:#1B5E20; border:1px solid #A5D6A7; font-size:0.7rem; font-weight:700; padding:2px 8px; border-radius:12px;">
          🌐 Live Web + PDF Grounded
        </span>
      </div>
    `;
  } else if (data.agent_mode === "graphflow") {
    const be = data.budget_evaluation || {};
    const totalVal = be.combined_total_inr || 0;
    const isEst = (be.estimated_total_inr || 0) > 0;
    const statusLabel = be.budget_status === "over_budget"
      ? "Over Budget"
      : (be.budget_status === "no_budget_cap"
        ? (isEst ? "Estimated" : "Verified")
        : (isEst ? "Estimated Within Budget" : "Verified Within Budget"));
    const statusBg = be.budget_status === "over_budget" ? "#FDECEA" : "#EBF2F7";
    const statusColor = be.budget_status === "over_budget" ? "#B71C1C" : "#0F283C";
    agentBadgeHtml = `
      <div style="margin-bottom:8px; display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
        <span style="background:#0F283C; color:#F4D06F; font-size:0.7rem; font-weight:700; padding:2px 8px; border-radius:12px;">
          🧭 Multi-Agent Itinerary
        </span>
        ${totalVal > 0 ? `
          <span style="background:${statusBg}; color:${statusColor}; border:1px solid #C8963E; font-size:0.7rem; font-weight:700; padding:2px 8px; border-radius:12px;">
            ₹${totalVal.toLocaleString("en-IN")} (${statusLabel})${be.max_budget_inr ? ` &bull; Cap: ₹${be.max_budget_inr.toLocaleString("en-IN")}` : ""}
          </span>
        ` : ""}
      </div>
    `;
  }

  let hitlChatHtml = "";
  if (data.agent_mode === "graphflow") {
    const ts = data.trip_summary || {};
    const assumedNotes = [];
    if (ts.origin_assumed) assumedNotes.push(`Origin: ${ts.origin || "Bhubaneswar"}`);
    if (ts.destination_assumed) assumedNotes.push(`Hub: ${ts.destination || "Puri"}`);
    if (!ts.max_budget_inr) assumedNotes.push("Budget: Flexible");
    if (assumedNotes.length > 0 || (data.hitl_options && data.hitl_options.length > 0)) {
      const optionsCards = (data.hitl_options || []).map((opt, idx) => {
        const icon = opt.booking_type === "hotel" ? "🏨" : (opt.booking_type === "flight" ? "✈️" : "🚆");
        const estTag = opt.is_estimated ? "Estimated" : "Verified";
        const encodedOpt = escapeForAttr(JSON.stringify(opt));
        const cardId = `inlineHitl_${Date.now()}_${idx}`;
        return `
          <div id="${cardId}" style="background:#FAF7F2; border:1px solid #D9CEBE; border-radius:8px; padding:10px 12px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;">
            <div style="flex:1; min-width:180px;">
              <div style="font-weight:700; font-size:0.82rem; color:#0F283C;">${icon} ${escapeHtml(opt.provider_name)}</div>
              <div style="font-size:0.74rem; color:#555; margin-top:2px;">${escapeHtml(opt.item_summary)} &bull; <strong>₹${Number(opt.total_inr).toLocaleString("en-IN")}</strong> (${estTag})</div>
            </div>
            <div style="display:flex; gap:6px; align-items:center;">
              <button type="button" onclick="prepareInlineHitlBooking('${cardId}', '${encodedOpt}')"
                style="background:#C8963E; color:#0F283C; border:none; border-radius:5px; padding:5px 10px; font-size:0.72rem; font-weight:700; cursor:pointer;">
                🛡️ Review &amp; Confirm
              </button>
              ${opt.deep_link_url ? `<a href="${escapeHtml(opt.deep_link_url)}" target="_blank" style="background:#102A43; color:#F4D06F; border-radius:5px; padding:5px 9px; font-size:0.72rem; font-weight:600; text-decoration:none;">Pre-filled Search &rarr;</a>` : ""}
              ${opt.portal_url ? `<a href="${escapeHtml(opt.portal_url)}" target="_blank" style="background:#0F283C; color:#FAF7F2; border-radius:5px; padding:5px 9px; font-size:0.72rem; font-weight:600; text-decoration:none;">Portal &rarr;</a>` : ""}
            </div>
          </div>
        `;
      }).join("");

      hitlChatHtml = `
        <div style="margin-top:12px; border:1px solid #C8963E; border-radius:10px; padding:10px 12px; background:#FFFDF7;">
          <div style="font-size:0.75rem; font-weight:700; color:#0F283C; margin-bottom:6px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
            <span>🛡️ Human-in-the-Loop Confirmation</span>
            ${ts.days ? `<span style="background:#EBF2F7; color:#0F283C; padding:2px 7px; border-radius:10px; font-size:0.68rem;">${ts.days} Days / ${ts.nights} Nights</span>` : ""}
          </div>
          ${assumedNotes.length > 0 ? `
            <div style="font-size:0.72rem; color:#664D03; background:#FFF8E1; border-radius:5px; padding:5px 8px; margin-bottom:8px;">
              Assumed defaults: <strong>${escapeHtml(assumedNotes.join(" • "))}</strong>. Reply with your city, dates, travelers, or budget to customize.
            </div>
          ` : ""}
          ${optionsCards ? `<div style="display:flex; flex-direction:column; gap:8px;">${optionsCards}</div>` : ""}
        </div>
      `;
    }
  }

  let fallbackBadgeHtml = "";
  if (data.graphflow_fallback) {
    fallbackBadgeHtml = `
      <div style="margin-bottom:8px; display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
        <span title="${escapeHtml(data.fallback_reason || "Multi-agent planner unavailable")}" style="background:#FFF8E1; color:#8D6E00; border:1px solid #F4D06F; font-size:0.7rem; font-weight:700; padding:2px 8px; border-radius:12px;">
          ⚠️ RAG Fallback Mode (Multi-agent planner hit a temporary error)
        </span>
      </div>
    `;
  }

  let imageStripHtml = "";
  if (data.places && data.places.length > 0 && (data.agent_mode === "graphflow" || data.graphflow_fallback)) {
    const thumbs = data.places.slice(0, 4).map(p => `
      <a href="/places?place=${encodeURIComponent(p.id)}" target="_blank" style="text-decoration:none; flex:0 0 auto; width:112px; border:1px solid #D9CEBE; border-radius:8px; overflow:hidden; background:#FAF7F2; box-shadow:0 2px 5px rgba(0,0,0,0.05);">
        <img src="${escapeHtml(p.image_url || ('/static/images/places/' + p.id + '.jpg'))}" alt="${escapeHtml(p.name)}" onerror="this.onerror=null; this.src='/static/images/places/' + ('${escapeHtml(p.id)}' || 'bhubaneswar') + '.jpg';" style="width:100%; height:64px; object-fit:cover; display:block;">
        <div style="padding:4px 6px; font-size:0.68rem; font-weight:700; color:#0F283C; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(p.name)}</div>
      </a>
    `).join("");
    imageStripHtml = `
      <div style="display:flex; gap:8px; overflow-x:auto; padding:4px 0 8px 0; margin-bottom:6px;">
        ${thumbs}
      </div>
    `;
  }

  let costBreakdownHtml = "";
  if (data.cost_breakdown && data.cost_breakdown.length > 0) {
    const cbCards = data.cost_breakdown.map(cb => {
      const badgeBg = cb.status === "EXCLUDED" ? "#ECEFF1" : (cb.status === "VERIFIED" ? "#E8F5E9" : "#E3F2FD");
      const badgeColor = cb.status === "EXCLUDED" ? "#546E7A" : (cb.status === "VERIFIED" ? "#1B5E20" : "#0D47A1");
      return `
        <div style="background:#FAF7F2; border:1px solid #E5DFD4; border-radius:8px; padding:8px 10px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <strong style="font-size:0.8rem; color:#0F283C;">${escapeHtml(cb.category)}</strong>
            <span style="background:${badgeBg}; color:${badgeColor}; font-size:0.68rem; font-weight:700; padding:2px 7px; border-radius:10px;">${escapeHtml(cb.amount_label)}</span>
          </div>
          <div style="font-size:0.72rem; color:#555; margin-top:3px;">${escapeHtml(cb.detail)}</div>
        </div>
      `;
    }).join("");
    costBreakdownHtml = `
      <div style="margin-top:12px; display:flex; flex-direction:column; gap:6px;">
        ${cbCards}
      </div>
    `;
  }

  let sourcesByCategoryHtml = "";
  if (data.sources_by_category && Object.keys(data.sources_by_category).length > 0) {
    const catSections = Object.entries(data.sources_by_category).map(([cat, items]) => {
      const itemRows = (items || []).map(item => {
        const st = item.status || "UNVERIFIED";
        const pillBg = st === "PDF GROUNDED" ? "#E8F5E9" : (st === "VERIFIED" ? "#E3F2FD" : (st === "ESTIMATED" ? "#EBF2F7" : "#FFF8E1"));
        const pillColor = st === "PDF GROUNDED" ? "#1B5E20" : (st === "VERIFIED" ? "#0D47A1" : (st === "ESTIMATED" ? "#0F283C" : "#8D6E00"));
        const titleHtml = item.url
          ? `<a href="${escapeHtml(item.url)}" target="_blank" style="color:#0F283C; font-weight:700; text-decoration:underline;">${escapeHtml(item.title)}</a>`
          : `<strong style="color:#0F283C;">${escapeHtml(item.title)}</strong>`;
        return `
          <div style="border-top:1px solid #EAE2D6; padding-top:6px; margin-top:6px; font-size:0.73rem;">
            <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
              <span style="background:${pillBg}; color:${pillColor}; font-size:0.62rem; font-weight:800; padding:1px 6px; border-radius:4px; letter-spacing:0.3px;">${escapeHtml(st)}</span>
              ${titleHtml}
            </div>
            ${item.claim ? `<div style="color:#555; margin-top:3px;">Claim: ${escapeHtml(item.claim)}</div>` : ""}
          </div>
        `;
      }).join("");
      return `
        <details open style="background:#FAF7F2; border:1px solid #E2D9CC; border-radius:8px; padding:8px 10px;">
          <summary style="cursor:pointer; font-weight:700; font-size:0.79rem; color:#0F283C;">${escapeHtml(cat)} (${items.length})</summary>
          ${itemRows}
        </details>
      `;
    }).join("");
    sourcesByCategoryHtml = `
      <div style="margin-top:12px; border:1px solid #E2D9CC; border-radius:10px; padding:10px 12px; background:#FFFFFF;">
        <div style="font-weight:700; font-size:0.84rem; color:#0F283C;">Sources by Category</div>
        <div style="font-size:0.71rem; color:#666; margin:2px 0 8px 0;">Expand each category to review the claim, verification status, and source link.</div>
        <div style="display:flex; flex-direction:column; gap:7px;">
          ${catSections}
        </div>
      </div>
    `;
  }

  let validationNotesHtml = "";
  if (data.validation_notes && data.validation_notes.length > 0) {
    const noteItems = data.validation_notes.map(n => `<li style="margin:2px 0;">${escapeHtml(n)}</li>`).join("");
    validationNotesHtml = `
      <div style="margin-top:10px; border:1px solid #E5DFD4; border-radius:8px; padding:9px 12px; background:#FAF7F2;">
        <div style="font-size:0.68rem; font-weight:800; letter-spacing:0.5px; color:#5D6D7E; text-transform:uppercase; margin-bottom:4px;">Validation Notes</div>
        <ul style="margin:0 0 0 16px; padding:0; font-size:0.73rem; color:#555;">
          ${noteItems}
        </ul>
      </div>
    `;
  }

  let followUpHtml = "";
  if (data.follow_up_suggestions && data.follow_up_suggestions.length > 0) {
    const chips = data.follow_up_suggestions.map(s => `
      <button type="button" onclick="askPreset('${escapeForAttr(s)}')" style="padding:5px 10px; border:1px solid #C8963E; border-radius:16px; background:#FFFDF7; color:#0F283C; font-size:0.74rem; font-weight:600; cursor:pointer;">
        ✨ ${escapeHtml(s)}
      </button>
    `).join("");
    followUpHtml = `
      <div style="margin-top:10px; padding-top:8px; border-top:1px dashed #E2D9CC;">
        <div style="font-size:0.68rem; font-weight:800; letter-spacing:0.4px; color:#5D6D7E; text-transform:uppercase; margin-bottom:6px;">Suggested Follow-ups</div>
        <div style="display:flex; flex-wrap:wrap; gap:6px;">${chips}</div>
      </div>
    `;
  }

  row.innerHTML = `
    <div class="avatar assistant-avatar">🏛️</div>
    <div class="msg-bubble">
      ${agentBadgeHtml}
      ${fallbackBadgeHtml}
      ${imageStripHtml}
      <div class="msg-text">${formattedAnswer}</div>
      ${costBreakdownHtml}
      ${hitlChatHtml}
      ${sourcesByCategoryHtml}
      ${validationNotesHtml}
      ${weatherHtml}
      ${placesHtml}
      ${citationsHtml}
      ${followUpHtml}
    </div>
  `;
  container.appendChild(row);
}

// Loading Spinner Bubble
function appendLoadingIndicator() {
  const container = document.getElementById("chatContainer");
  const row = document.createElement("div");
  row.className = "msg-row assistant-row";
  row.innerHTML = `
    <div class="avatar assistant-avatar">🏛️</div>
    <div class="msg-bubble" style="background:#F6F3EE;">
      <div class="typing-dots">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>
    </div>
  `;
  container.appendChild(row);
  return row;
}

function appendErrorMessage(text) {
  const container = document.getElementById("chatContainer");
  const row = document.createElement("div");
  row.className = "msg-row assistant-row";
  row.innerHTML = `
    <div class="avatar assistant-avatar">⚠️</div>
    <div class="msg-bubble" style="background:#FFF1F0; border-color:#FFCCC7; color:#A8071A;">
      ${escapeHtml(text)}
    </div>
  `;
  container.appendChild(row);
}

function toggleCitations(btn) {
  const drawer = btn.closest(".msg-bubble").querySelector(".citations-drawer");
  if (!drawer) return;
  drawer.classList.toggle("open");
  if (drawer.classList.contains("open")) {
    btn.innerHTML = btn.innerHTML.replace("▼", "▲");
  } else {
    btn.innerHTML = btn.innerHTML.replace("▲", "▼");
  }
}

// Reset Conversation
function clearChat() {
  chatHistory = [];
  lastEvaluatedQuery = "";
  const container = document.getElementById("chatContainer");
  container.innerHTML = `
    <div class="welcome-hero" id="welcomeHero">
      <div class="hero-wheel-badge">
        <svg viewBox="0 0 100 100" class="hero-wheel" fill="none">
          <circle cx="50" cy="50" r="44" stroke="#D4AF37" stroke-width="3"/>
          <circle cx="50" cy="50" r="16" stroke="#D4AF37" stroke-width="2.5"/>
          <circle cx="50" cy="50" r="6" fill="#D4AF37"/>
          <line x1="50" y1="6" x2="50" y2="34" stroke="#D4AF37" stroke-width="2"/>
          <line x1="50" y1="66" x2="50" y2="94" stroke="#D4AF37" stroke-width="2"/>
          <line x1="6" y1="50" x2="34" y2="50" stroke="#D4AF37" stroke-width="2"/>
          <line x1="66" y1="50" x2="94" y2="50" stroke="#D4AF37" stroke-width="2"/>
        </svg>
      </div>
      <h3>Namaskar! Welcome to the Odisha Tourism Guide</h3>
      <p>
        Explore the timeless heritage, architectural marvels, coastal wonders, and rich history of Odisha.
        Every answer is strictly grounded in validated tourism documents with source citations.
      </p>
    </div>
  `;
}

// Open Retrieval Inspector for a given query
async function openInspectorForQuery(query) {
  if (!query) return;
  document.getElementById("inspectQueryText").innerText = query;
  document.getElementById("inspectorDrawer").classList.add("open");
  document.getElementById("drawerBackdrop").classList.add("open");

  const candidatesList = document.getElementById("candidatesList");
  candidatesList.innerHTML = `<p style="padding:10px; color:#666;">Evaluating candidates...</p>`;

  try {
    const res = await fetch("/api/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: query, top_k: 5 })
    });
    const report = await res.json();
    renderInspectorReport(report);
  } catch (err) {
    candidatesList.innerHTML = `<p style="color:#B22D30;">Failed to load inspection details.</p>`;
  }
}

function openInspectorForLastQuery() {
  const query = lastEvaluatedQuery || "When was the Jagannath Temple at Puri built?";
  openInspectorForQuery(query);
}

function closeInspector() {
  document.getElementById("inspectorDrawer").classList.remove("open");
  document.getElementById("drawerBackdrop").classList.remove("open");
}

// Render Inspection Details in Drawer
function renderInspectorReport(report) {
  const summary = report.summary || {};
  document.getElementById("candTotal").innerText = summary.total_candidates || 0;
  document.getElementById("candRetained").innerText = summary.retained_count || 0;
  document.getElementById("candDropped").innerText = summary.dropped_count || 0;
  document.getElementById("candChars").innerText = summary.retained_chars || 0;

  const list = document.getElementById("candidatesList");
  const candidates = report.candidates || [];

  if (!candidates.length) {
    list.innerHTML = `<p style="color:#666;">No candidate chunks met matching criteria.</p>`;
    return;
  }

  list.innerHTML = candidates.map(cand => {
    const isRetained = cand.status === "RETAINED";
    const statusClass = isRetained ? "retained" : "dropped";
    const statusBadge = isRetained ? "✅ RETAINED (HIGH CONFIDENCE)" : "❌ DROPPED (IRRELEVANT / WEAK)";
    const meta = cand.metadata || {};

    return `
      <div class="candidate-card ${statusClass}">
        <div class="candidate-card-header">
          <span class="candidate-id">Rank ${cand.rank}: ${cand.chunk_id}</span>
          <span class="candidate-score">Score: ${cand.score}</span>
        </div>
        <div class="status-tag ${statusClass}">${statusBadge}</div>
        <div class="candidate-reason">${escapeHtml(cand.reason)}</div>
        <div class="candidate-meta">
          <strong>Source:</strong> ${meta.source_file || 'N/A'} &bull; 
          <strong>Page:</strong> ${meta.page_numbers || 'N/A'} &bull; 
          <strong>Section:</strong> ${meta.section_heading || 'General'}
        </div>
        <div class="candidate-preview">${escapeHtml(cand.preview)}</div>
      </div>
    `;
  }).join("");
}

// Handle PDF Dry Run Upload & Chunk Inspection
let currentDryRunData = null;
let currentUploadedFile = null;

async function handleFileSelected(event) {
  const file = event.target.files[0];
  if (!file) return;
  currentUploadedFile = file;

  const statusBox = document.getElementById("dryRunStatus");
  statusBox.innerHTML = `
    <div style="background:#1E2B37; padding:8px; border-radius:4px; margin-top:6px; font-size:12px; color:#E2B357;">
      <em>⏳ Extracting & analyzing chunks from ${escapeHtml(file.name)}...</em>
    </div>
  `;

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/dry-run", {
      method: "POST",
      body: formData
    });
    const result = await res.json();
    if (res.ok) {
      currentDryRunData = result;
      const summary = result.summary || {};

      statusBox.innerHTML = `
        <div style="background:#2C3E50; padding:10px; border-radius:6px; margin-top:6px; font-size:12px; line-height:1.5;">
          <strong style="color:#4ECCA3;">✅ Dry-Run Completed:</strong><br>
          • File: <strong>${escapeHtml(result.file_name)}</strong><br>
          • Chunks: <strong>${summary.total_chunks || 0}</strong> &bull; Broken: <strong>${summary.broken_chunks_count || 0}</strong><br>
          • Tables: <strong>${summary.table_chunks_count || 0}</strong> &bull; Chars: ${(summary.total_extracted_chars || 0).toLocaleString()}<br>
          <button type="button" class="btn btn-outline" style="width:100%; margin-top:8px; padding:6px 10px; font-size:11px; background:#C8963E; color:#0F283C; font-weight:700; border:none; cursor:pointer;" onclick="openDryRunDrawer()">
            🔍 Open Chunk Inspector (${summary.total_chunks || 0} Chunks)
          </button>
        </div>
      `;

      const openBtn = document.getElementById("openDryRunBtn");
      if (openBtn) openBtn.style.display = "block";

      // Automatically open the Chunk Inspector Drawer so the user can inspect all chunks!
      openDryRunDrawer();
    } else {
      statusBox.innerHTML = `<div style="color:#FF6B6B; font-size:12px; margin-top:6px;">Error: ${escapeHtml(result.detail || result.error || 'Failed to process PDF')}</div>`;
    }
  } catch (err) {
    statusBox.innerHTML = `<div style="color:#FF6B6B; font-size:12px; margin-top:6px;">Upload failed: ${escapeHtml(err.message || 'Server connection error')}</div>`;
  } finally {
    event.target.value = ""; // Clear file input so re-selecting triggers change
  }
}

// Open / Close Dry Run Drawer
function openDryRunDrawer() {
  if (!currentDryRunData) return;
  const summary = currentDryRunData.summary || {};

  document.getElementById("dryRunFileName").innerText = currentDryRunData.file_name || "Uploaded PDF";
  document.getElementById("dryRunTotalChunks").innerText = summary.total_chunks || 0;
  document.getElementById("dryRunOptimalChunks").innerText = summary.optimal_chunks_count || 0;
  document.getElementById("dryRunTableChunks").innerText = summary.table_chunks_count || 0;
  document.getElementById("dryRunBrokenChunks").innerText = summary.broken_chunks_count || 0;

  // Reset Commit button & alert state
  const alertBox = document.getElementById("commitAlertBox");
  if (alertBox) {
    alertBox.style.display = "none";
    alertBox.innerHTML = "";
  }
  const commitBtn = document.getElementById("commitVectorBtn");
  if (commitBtn) {
    commitBtn.disabled = false;
    commitBtn.style.background = "#27AE60";
    commitBtn.style.opacity = "1";
    commitBtn.innerHTML = `
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"></path>
        <polyline points="17 21 17 13 7 13 7 21"></polyline>
        <polyline points="7 3 7 8 15 8"></polyline>
      </svg>
      Save to Vector DB
    `;
  }

  renderDryRunChunks(currentDryRunData.chunks || []);

  document.getElementById("dryRunDrawer").classList.add("open");
  document.getElementById("dryRunBackdrop").classList.add("open");
}

function closeDryRunDrawer() {
  document.getElementById("dryRunDrawer").classList.remove("open");
  document.getElementById("dryRunBackdrop").classList.remove("open");
}

// 1-Click Commit Evaluated PDF to Vector Database
async function commitCurrentPdfToVectorDb() {
  if (!currentUploadedFile) {
    alert("No PDF file selected. Please select a PDF file first.");
    return;
  }

  const commitBtn = document.getElementById("commitVectorBtn");
  const alertBox = document.getElementById("commitAlertBox");

  commitBtn.disabled = true;
  commitBtn.style.opacity = "0.7";
  commitBtn.innerHTML = `⏳ Indexing Vectors...`;

  alertBox.style.display = "block";
  alertBox.innerHTML = `
    <div style="background:#FEF9E7; border:1px solid #F9E79F; color:#7D6608; padding:8px 12px; border-radius:4px; font-size:0.8rem;">
      ⚙️ Extracting text, generating local FastEmbed vectors, and committing to Vector DB... Please wait.
    </div>
  `;

  const formData = new FormData();
  formData.append("file", currentUploadedFile);

  try {
    const res = await fetch("/api/commit-pdf", {
      method: "POST",
      body: formData
    });
    const result = await res.json();

    if (res.ok) {
      alertBox.innerHTML = `
        <div style="background:#D4EFDF; border:1px solid #A9DFBF; color:#196F3D; padding:10px 14px; border-radius:4px; font-size:0.82rem; line-height:1.4;">
          <strong>✅ Success!</strong> ${escapeHtml(result.message)}<br>
          <small>The chatbot can now immediately answer questions from <strong>${escapeHtml(result.file_name)}</strong>!</small>
        </div>
      `;
      commitBtn.style.background = "#7F8C8D";
      commitBtn.style.opacity = "1";
      commitBtn.innerHTML = `✅ Saved to Vector DB`;

      // Refresh Knowledge Base stats on the sidebar!
      loadStats();
    } else {
      alertBox.innerHTML = `
        <div style="background:#FADBD8; border:1px solid #F5B7B1; color:#922B21; padding:8px 12px; border-radius:4px; font-size:0.8rem;">
          ❌ Failed to commit: ${escapeHtml(result.detail || "Server error")}
        </div>
      `;
      commitBtn.disabled = false;
      commitBtn.style.opacity = "1";
      commitBtn.innerHTML = `Save to Vector DB`;
    }
  } catch (err) {
    alertBox.innerHTML = `
      <div style="background:#FADBD8; border:1px solid #F5B7B1; color:#922B21; padding:8px 12px; border-radius:4px; font-size:0.8rem;">
        ❌ Connection error: Could not reach backend server.
      </div>
    `;
    commitBtn.disabled = false;
    commitBtn.style.opacity = "1";
    commitBtn.innerHTML = `Save to Vector DB`;
  }
}

// Render Chunk Cards in Dry Run Drawer
function renderDryRunChunks(chunks) {
  const container = document.getElementById("dryRunChunksList");
  document.getElementById("chunkDisplayCount").innerText = chunks.length;

  if (!chunks || chunks.length === 0) {
    container.innerHTML = `<p style="color:#888; text-align:center; padding:20px;">No chunks matched your filter.</p>`;
    return;
  }

  container.innerHTML = chunks.map(c => {
    let badgeClass = "optimal";
    let badgeText = "OPTIMAL";
    let cardBorderClass = "optimal";

    if (c.is_broken) {
      badgeClass = "broken";
      badgeText = "BROKEN / TOO SHORT";
      cardBorderClass = "broken";
    } else if (c.has_table) {
      badgeClass = "table";
      badgeText = "TABLE DATA";
      cardBorderClass = "table";
    } else if (c.status === "SHORT") {
      badgeClass = "short";
      badgeText = "SHORT CHUNK";
    } else if (c.status === "OVERSIZED") {
      badgeClass = "short";
      badgeText = "LARGE CHUNK";
    }

    const pages = (c.page_numbers && c.page_numbers.length) ? `Pages ${c.page_numbers.join(', ')}` : "Page 1";

    return `
      <div class="chunk-card ${cardBorderClass}">
        <div class="chunk-card-header">
          <strong style="color:#0F283C; font-size:0.85rem;">${escapeHtml(c.chunk_id)}</strong>
          <span class="chunk-badge ${badgeClass}">${badgeText}</span>
        </div>
        <div class="chunk-meta-row">
          <span>📄 <strong>${escapeHtml(pages)}</strong></span> &bull;
          <span>📊 <strong>${c.word_count}</strong> words (${c.char_count} chars)</span> &bull;
          <span>🏷️ <em>${escapeHtml(c.section_heading || 'General')}</em></span>
        </div>
        <div class="candidate-preview" id="preview_${c.chunk_id}">
          ${escapeHtml(c.preview)}
        </div>
        <div class="chunk-full-text" id="full_${c.chunk_id}" style="display:none; margin-top:8px;">${escapeHtml(c.full_text)}</div>
        <button type="button" class="chunk-toggle-btn" onclick="toggleChunkFullText('${c.chunk_id}', this)">
          ▶ Show Full Chunk Text
        </button>
      </div>
    `;
  }).join("");
}

// Toggle between snippet preview and full chunk text
function toggleChunkFullText(chunkId, btn) {
  const fullEl = document.getElementById(`full_${chunkId}`);
  const prevEl = document.getElementById(`preview_${chunkId}`);
  if (!fullEl) return;

  if (fullEl.style.display === "none") {
    fullEl.style.display = "block";
    if (prevEl) prevEl.style.display = "none";
    btn.innerText = "▲ Hide Full Text";
  } else {
    fullEl.style.display = "none";
    if (prevEl) prevEl.style.display = "block";
    btn.innerText = "▶ Show Full Chunk Text";
  }
}

// Filter Chunks by Search Input & Dropdown
function filterDryRunChunks() {
  if (!currentDryRunData || !currentDryRunData.chunks) return;

  const searchTerm = (document.getElementById("chunkSearchInput").value || "").toLowerCase().trim();
  const filterType = document.getElementById("chunkFilterSelect").value;

  let filtered = currentDryRunData.chunks.filter(c => {
    // Dropdown filter
    if (filterType === "tables" && !c.has_table) return false;
    if (filterType === "broken" && !c.is_broken && c.status !== "SHORT") return false;

    // Search term filter
    if (searchTerm) {
      const matchText = (c.full_text || "").toLowerCase();
      const matchId = (c.chunk_id || "").toLowerCase();
      const matchHeading = (c.section_heading || "").toLowerCase();
      return matchText.includes(searchTerm) || matchId.includes(searchTerm) || matchHeading.includes(searchTerm);
    }
    return true;
  });

  renderDryRunChunks(filtered);
}

// Helpers
function scrollChatToBottom() {
  const c = document.getElementById("chatContainer");
  c.scrollTop = c.scrollHeight;
}

function escapeHtml(text) {
  return (text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function escapeForAttr(text) {
  return (text || "").replace(/'/g, "\\'").replace(/"/g, "&quot;");
}

// Markdown parser for headings, rules, bold, italics, quotes, and lists
function renderMarkdown(md) {
  if (!md) return "";
  const lines = escapeHtml(md).split("\n");
  const out = [];
  let inList = false;

  const formatInline = (text) => {
    let t = text;
    // Bold first
    t = t.replace(/\*\*([^\n*]+?)\*\*/g, "<strong>$1</strong>");
    // Strict single-line italics (never swallow bullet markers or cross lines)
    t = t.replace(/\*(?!\s)([^*\n]+?)(?<!\s)\*/g, "<em>$1</em>");
    return t;
  };

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    const trimmed = line.trim();

    if (/^[-*_]{3,}$/.test(trimmed)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push("<hr style='border:none; border-top:1px solid #E5DFD4; margin:10px 0;'>");
      continue;
    }

    const hMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (hMatch) {
      if (inList) { out.push("</ul>"); inList = false; }
      const level = hMatch[1].length;
      const fontSize = level <= 2 ? "1.02rem" : "0.94rem";
      out.push(`<div style="font-weight:700; color:#0F283C; font-size:${fontSize}; margin:10px 0 4px 0;">${formatInline(hMatch[2])}</div>`);
      continue;
    }

    const bMatch = line.match(/^\s*(?:[-*])\s+(.*)$/);
    if (bMatch) {
      if (!inList) { out.push("<ul style='margin:6px 0 6px 20px; padding-left:4px;'>"); inList = true; }
      out.push(`<li style="margin:2px 0;">${formatInline(bMatch[1])}</li>`);
      continue;
    }

    const qMatch = line.match(/^&gt;\s*(.*)$/);
    if (qMatch) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<blockquote style='border-left:3px solid #C8963E; padding-left:10px; margin:6px 0; color:#555;'>${formatInline(qMatch[1])}</blockquote>`);
      continue;
    }

    if (inList) {
      out.push("</ul>");
      inList = false;
    }

    if (trimmed === "") {
      out.push("<div style='height:6px;'></div>");
    } else {
      out.push(`<div>${formatInline(line)}</div>`);
    }
  }

  if (inList) out.push("</ul>");
  return out.join("");
}

// Toggle sidebar on mobile
const toggleBtn = document.getElementById("toggleSidebarBtn");
if (toggleBtn) {
  toggleBtn.addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("mobile-open");
  });
}

// -------------------------------------------------------------
// Interactive Travel Concierge Modal (Stays & Trains)
// -------------------------------------------------------------

function closeConciergeModal() {
  const m = document.getElementById("conciergeModal");
  const b = document.getElementById("conciergeModalBackdrop");
  if (m) m.style.display = "none";
  if (b) b.style.display = "none";
}

// Open Hotel Recommendation Concierge
async function openHotelConcierge(destinationId, destinationName) {
  const modal = document.getElementById("conciergeModal");
  const backdrop = document.getElementById("conciergeModalBackdrop");
  const icon = document.getElementById("conciergeModalIcon");
  const title = document.getElementById("conciergeModalTitle");
  const subtitle = document.getElementById("conciergeModalSubtitle");
  const body = document.getElementById("conciergeModalBody");

  if (!modal) return;
  modal.style.display = "flex";
  backdrop.style.display = "block";

  icon.innerText = "🏨";
  title.innerText = `Curated Stays: ${destinationName || destinationId}`;
  subtitle.innerText = "Government Certified OTDC & Eco-Retreat verified properties";
  body.innerHTML = `
    <div style="text-align:center; padding:40px; color:#666;">
      <div style="font-size:1.2rem; font-weight:700; color:#0F283C; margin-bottom:8px;">Finding Best Accommodations & Room Rates...</div>
      <div style="font-size:0.8rem; color:#888;">Fetching room types, amenities, and verified tariff details</div>
    </div>
  `;

  try {
    const res = await fetch(`/api/recommendations/hotels?destination=${encodeURIComponent(destinationId)}`);
    const data = await res.json();

    if (!res.ok || !data.hotels || data.hotels.length === 0) {
      body.innerHTML = `<div style="text-align:center; padding:30px; color:#888;">No hotel options found for this destination.</div>`;
      return;
    }

    body.innerHTML = `
      <div style="background:#FFF9E6; border:1px solid #F4D06F; border-left:4px solid #C8963E; border-radius:6px; padding:10px 14px; margin-bottom:16px; font-size:0.8rem; color:#664D03;">
        ${escapeHtml(data.recommended_stay_tip)}
      </div>

      <div style="display:flex; flex-direction:column; gap:16px;">
        ${data.hotels.map(h => `
          <div style="background:#FFFFFF; border:1px solid #E2D9CC; border-radius:10px; overflow:hidden; box-shadow:0 3px 10px rgba(0,0,0,0.05);">
            <div style="padding:14px 16px; background:#F8F5EE; border-bottom:1px solid #E2D9CC; display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:8px;">
              <div>
                <div style="display:flex; align-items:center; gap:8px;">
                  <h4 style="margin:0; font-size:1rem; color:#0F283C;">${escapeHtml(h.hotel_name)}</h4>
                  <span style="background:#0F283C; color:#F4D06F; font-size:0.7rem; padding:2px 6px; border-radius:4px; font-weight:700;">★ ${h.rating} (${h.reviews_count})</span>
                </div>
                <div style="font-size:0.75rem; color:#666; margin-top:3px;">
                  📍 ${escapeHtml(h.distance_to_attraction)} &bull; <span style="color:#C8963E; font-weight:600;">${escapeHtml(h.property_type)}</span>
                </div>
              </div>
              <a href="${escapeHtml(h.direct_booking_url)}" target="_blank" style="background:#C8963E; color:#0F283C; font-size:0.75rem; font-weight:700; padding:6px 12px; border-radius:6px; text-decoration:none; display:inline-flex; align-items:center; gap:4px;">
                Book Official Portal &rarr;
              </a>
            </div>

            <div style="padding:14px 16px;">
              <h5 style="margin:0 0 10px 0; font-size:0.82rem; color:#0F283C; text-transform:uppercase; letter-spacing:0.5px;">Recommended Rooms & Tariffs:</h5>
              <div style="display:flex; flex-direction:column; gap:10px;">
                ${h.rooms.map(r => `
                  <div style="background:#FAF7F2; border:1px solid #E8E0D2; border-radius:8px; padding:12px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                    <div style="flex:1; min-width:220px;">
                      <div style="display:flex; align-items:center; gap:6px;">
                        <span style="font-weight:700; font-size:0.88rem; color:#0F283C;">${escapeHtml(r.room_type)}</span>
                        <span style="font-size:0.68rem; background:#D4EDDA; color:#155724; padding:2px 6px; border-radius:4px; font-weight:600;">${escapeHtml(r.availability_tag)}</span>
                      </div>
                      <div style="font-size:0.74rem; color:#555; margin-top:2px;">
                        🛏️ ${escapeHtml(r.bed_type)} &bull; 👥 ${escapeHtml(r.occupancy)} &bull; ☕ ${escapeHtml(r.meal_plan)}
                      </div>
                      <div style="display:flex; flex-wrap:wrap; gap:4px; margin-top:6px;">
                        ${(r.amenities || []).map(a => `<span style="font-size:0.68rem; background:#EDE6DA; color:#333; padding:2px 6px; border-radius:3px;">${escapeHtml(a)}</span>`).join("")}
                      </div>
                    </div>
                    <div style="text-align:right;">
                      <div style="font-size:1.15rem; font-weight:800; color:#1C3D5A;">${escapeHtml(r.price_per_night)}</div>
                      <div style="font-size:0.68rem; color:#28A745; margin-bottom:6px;">${escapeHtml(r.cancellation_policy)}</div>
                      <div style="display:flex; gap:6px; justify-content:flex-end; flex-wrap:wrap;">
                        <button type="button"
                          onclick="prepareHitlBooking({ booking_type: 'hotel', provider_name: '${escapeForAttr(h.hotel_name)}', item_summary: '${escapeForAttr(r.room_type)}', destination: '${escapeForAttr(data.destination_name)}', total_inr: ${Number(r.price_numeric) || 1650}, is_estimated: ${r.is_estimated !== false}, cancellation_policy: '${escapeForAttr(r.cancellation_policy)}', portal_url: '${escapeForAttr(h.direct_booking_url)}' })"
                          style="background:#C8963E; color:#0F283C; font-size:0.72rem; padding:5px 10px; border-radius:4px; border:none; cursor:pointer; font-weight:700;">
                          ✅ Confirm & Hold
                        </button>
                        <a href="${escapeHtml(h.direct_booking_url)}" target="_blank" style="background:#0F283C; color:#FAF7F2; font-size:0.72rem; padding:5px 10px; border-radius:4px; text-decoration:none; font-weight:600; display:inline-block;">
                          Portal &rarr;
                        </a>
                      </div>
                    </div>
                  </div>
                `).join("")}
              </div>
            </div>
          </div>
        `).join("")}
      </div>
    `;
  } catch (err) {
    body.innerHTML = `<div style="text-align:center; padding:30px; color:#C0392B;">Error loading hotel recommendations.</div>`;
  }
}

// Open Train Ticket Concierge
let selectedChatTrainOrigin = null;

async function openTrainConcierge(destStationCode, destName, customOrigin) {
  const modal = document.getElementById("conciergeModal");
  const backdrop = document.getElementById("conciergeModalBackdrop");
  const icon = document.getElementById("conciergeModalIcon");
  const title = document.getElementById("conciergeModalTitle");
  const subtitle = document.getElementById("conciergeModalSubtitle");
  const body = document.getElementById("conciergeModalBody");

  if (!modal) return;
  modal.style.display = "flex";
  backdrop.style.display = "block";

  if (customOrigin) selectedChatTrainOrigin = customOrigin;

  icon.innerText = "🚆";
  title.innerText = `Train Travel Concierge: To ${destName || destStationCode}`;
  subtitle.innerText = "Curated fastest express, sleeper, and best-value trains";
  body.innerHTML = `
    <div style="text-align:center; padding:40px; color:#666;">
      <div style="font-size:1.2rem; font-weight:700; color:#0F283C; margin-bottom:8px;">Finding Optimal Trains & Timetables...</div>
      <div style="font-size:0.8rem; color:#888;">Analyzing route speed, seat availability, and fare options</div>
    </div>
  `;

  try {
    let originParam = selectedChatTrainOrigin;
    if (!originParam) {
      originParam = (lastEvaluatedQuery.toLowerCase().includes("kolkata")) ? "KOLKATA" : "BBS";
    }

    const res = await fetch(`/api/recommendations/trains?destination_code=${encodeURIComponent(destStationCode)}&origin_city=${encodeURIComponent(originParam)}`);
    const data = await res.json();

    if (!res.ok || !data.trains || data.trains.length === 0) {
      body.innerHTML = `<div style="text-align:center; padding:30px; color:#888;">No trains found for this route.</div>`;
      return;
    }

    body.innerHTML = `
      <!-- Origin Station Selector Toolbar -->
      <div style="background:#FAF7F2; border:1px solid #D9CEBE; border-radius:8px; padding:10px 14px; margin-bottom:12px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <div style="display:flex; align-items:center; gap:8px;">
          <span style="font-size:0.8rem; font-weight:700; color:#0F283C;">🚉 Traveling From:</span>
          <select onchange="openTrainConcierge('${destStationCode}', '${escapeForAttr(destName)}', this.value)" style="padding:4px 8px; border-radius:4px; border:1px solid #C8963E; font-size:0.8rem; font-weight:600; background:#FFF; color:#0F283C; cursor:pointer;">
            <option value="BBS" ${data.origin_code === 'BBS' ? 'selected' : ''}>Bhubaneswar Central (BBS)</option>
            <option value="HWH" ${data.origin_code === 'HWH' ? 'selected' : ''}>Kolkata / Howrah (HWH)</option>
            <option value="NDLS" ${data.origin_code === 'NDLS' ? 'selected' : ''}>New Delhi (NDLS)</option>
            <option value="CTC" ${data.origin_code === 'CTC' ? 'selected' : ''}>Cuttack Junction (CTC)</option>
            <option value="BAM" ${data.origin_code === 'BAM' ? 'selected' : ''}>Berhampur (BAM)</option>
            <option value="SBP" ${data.origin_code === 'SBP' ? 'selected' : ''}>Sambalpur (SBP)</option>
          </select>
        </div>
        <span style="font-size:0.75rem; color:#666;">Destination: <strong>${escapeHtml(data.destination_name)} (${escapeHtml(data.destination_code)})</strong></span>
      </div>

      <div style="background:#EBF5FB; border:1px solid #AED6F1; border-left:4px solid #3498DB; border-radius:6px; padding:10px 14px; margin-bottom:14px; font-size:0.8rem; color:#1B4F72;">
        ${escapeHtml(data.travel_tip)}
      </div>

      <div style="display:flex; flex-direction:column; gap:14px;">
        ${data.trains.map(t => {
          const prefilledIxigoUrl = `https://www.ixigo.com/trains/trains-list?origin=${encodeURIComponent(data.origin_code)}&destination=${encodeURIComponent(data.destination_code)}`;
          const irctcSearchUrl = `https://www.irctc.co.in/nget/train-search`;

          return `
          <div style="background:#FFFFFF; border:1px solid #E2D9CC; border-radius:10px; padding:14px 16px; box-shadow:0 3px 10px rgba(0,0,0,0.05);">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:8px;">
              <div>
                <div style="display:flex; align-items:center; gap:8px;">
                  <span style="font-weight:800; font-size:1.05rem; color:#0F283C;">${escapeHtml(t.train_name)}</span>
                  <span style="font-size:0.75rem; color:#666;">(#${escapeHtml(t.train_number)})</span>
                  <span style="background:#FFF3CD; color:#856404; font-size:0.68rem; padding:2px 6px; border-radius:4px; font-weight:700;">${escapeHtml(t.recommendation_badge)}</span>
                </div>
                <div style="font-size:0.75rem; color:#777; margin-top:3px;">
                  Route: <strong>${escapeHtml(data.origin_code)} &rarr; ${escapeHtml(data.destination_code)}</strong> &bull; Runs: <strong>${(t.runs_on || []).join(", ")}</strong>
                </div>
              </div>
              <div style="text-align:right;">
                <div style="font-size:1.1rem; font-weight:800; color:#0F283C;">${escapeHtml(t.departure_time)} &rarr; ${escapeHtml(t.arrival_time)}</div>
                <div style="font-size:0.72rem; color:#555;">Duration: <strong>${escapeHtml(t.duration)}</strong></div>
              </div>
            </div>

            <div style="margin-top:14px; border-top:1px solid #F0ECE4; padding-top:12px;">
              <div style="font-size:0.75rem; font-weight:700; color:#555; margin-bottom:8px; text-transform:uppercase;">Classes & Fare Breakdown:</div>
              <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(130px, 1fr)); gap:8px;">
                ${t.classes.map(c => `
                  <div style="background:#FAF7F2; border:1px solid #E2D9CC; border-radius:6px; padding:8px 10px; display:flex; flex-direction:column; gap:2px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                      <strong style="color:#0F283C; font-size:0.85rem;">${escapeHtml(c.travel_class)}</strong>
                      <span style="font-weight:800; color:#1C3D5A; font-size:0.85rem;">${escapeHtml(c.fare_estimate)}</span>
                    </div>
                    <div style="font-size:0.68rem; color:#555;">${escapeHtml(c.class_name)}</div>
                    <div style="font-size:0.68rem; color:#28A745; font-weight:600; margin-top:2px;">${escapeHtml(c.availability_status)}</div>
                  </div>
                `).join("")}
              </div>

              <div style="margin-top:12px; display:flex; justify-content:flex-end; gap:8px; flex-wrap:wrap;">
                ${(t.classes && t.classes.length > 0) ? `
                  <button type="button"
                    onclick="prepareHitlBooking({ booking_type: 'train', provider_name: '${escapeForAttr(t.train_name)} (#${escapeForAttr(t.train_number)})', item_summary: '${escapeForAttr(t.classes[0].class_name)} (${escapeForAttr(t.classes[0].travel_class)})', origin: '${escapeForAttr(data.origin_code)}', destination: '${escapeForAttr(data.destination_name)}', total_inr: ${Number(t.classes[0].fare_numeric) || 180}, is_estimated: ${t.classes[0].is_estimated !== false}, portal_url: '${escapeForAttr(irctcSearchUrl)}' })"
                    style="background:#27AE60; color:#FFFFFF; font-size:0.75rem; font-weight:700; padding:6px 14px; border-radius:5px; border:none; cursor:pointer; display:inline-flex; align-items:center; gap:6px;">
                    ✅ Confirm & Hold (${escapeHtml(t.classes[0].travel_class)} ${escapeHtml(t.classes[0].fare_estimate)})
                  </button>
                ` : ""}
                <a href="${prefilledIxigoUrl}" target="_blank" style="background:#102A43; color:#FAF7F2; font-size:0.75rem; font-weight:600; padding:6px 14px; border-radius:5px; text-decoration:none; display:inline-flex; align-items:center; gap:6px;">
                  🔍 Pre-filled Live Seats (${data.origin_code} &rarr; ${data.destination_code}) &rarr;
                </a>
                <a href="${escapeHtml(t.direct_booking_url)}" target="_blank" style="background:#1C3D5A; color:#F4D06F; font-size:0.75rem; font-weight:600; padding:6px 14px; border-radius:5px; text-decoration:none; display:inline-flex; align-items:center; gap:6px; border:1px solid #C8963E;">
                  ⚡ Train #${t.train_number} Live Status &rarr;
                </a>
                <a href="${irctcSearchUrl}" target="_blank" style="background:#C8963E; color:#0F283C; font-size:0.75rem; font-weight:700; padding:6px 14px; border-radius:5px; text-decoration:none; display:inline-flex; align-items:center; gap:6px;">
                  Book on IRCTC &rarr;
                </a>
              </div>
            </div>
          </div>
          `;
        }).join("")}
      </div>
    `;
  } catch (err) {
    body.innerHTML = `<div style="text-align:center; padding:30px; color:#C0392B;">Error loading train recommendations.</div>`;
  }
}

// Inline HITL Booking Prepare & Confirm inside chat bubbles (with Cancel -> Restore, never hides permanently)
const _inlineHitlOriginalHtml = {};

function restoreInlineHitlCard(cardId) {
  const card = document.getElementById(cardId);
  if (!card || !_inlineHitlOriginalHtml[cardId]) return;
  card.style.background = "#FAF7F2";
  card.style.borderColor = "#D9CEBE";
  card.innerHTML = _inlineHitlOriginalHtml[cardId];
}

async function prepareInlineHitlBooking(cardId, encodedPayload) {
  const card = document.getElementById(cardId);
  if (!card) return;
  if (!currentUserAuthenticated) {
    openAuthModal(
      "Sign in is required before confirming a booking.",
      () => prepareInlineHitlBooking(cardId, encodedPayload),
      "Cancel"
    );
    return;
  }
  if (!_inlineHitlOriginalHtml[cardId]) {
    _inlineHitlOriginalHtml[cardId] = card.innerHTML;
  }
  let payload;
  try {
    payload = JSON.parse(encodedPayload);
  } catch (e) {
    return;
  }

  card.innerHTML = `<div style="font-size:0.78rem; color:#0F283C; font-weight:600;">Preparing confirmation token...</div>`;
  try {
    const res = await fetch("/api/bookings/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        booking_type: payload.booking_type,
        provider_name: payload.provider_name,
        item_summary: payload.item_summary,
        origin: payload.origin || null,
        destination: payload.destination,
        travelers: Number(payload.travelers) || 1,
        total_inr: Number(payload.total_inr),
        currency: "INR",
        is_estimated: payload.is_estimated !== false,
        cancellation_policy: payload.cancellation_policy || "Refer to provider terms before final payment."
      })
    });
    const data = await res.json();
    if (!res.ok) {
      card.innerHTML = `<div style="color:#B71C1C; font-size:0.78rem; font-weight:600;">⚠️ ${escapeHtml(data.detail || "Unable to prepare booking.")} <button type="button" onclick="restoreInlineHitlCard('${cardId}')" style="margin-left:8px; padding:2px 7px; font-size:0.7rem; cursor:pointer;">Undo</button></div>`;
      return;
    }
    const estLabel = data.is_estimated ? "Estimated" : "Live Verified";
    card.style.background = "#FFF8E7";
    card.style.borderColor = "#C8963E";
    card.innerHTML = `
      <div style="width:100%; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;">
        <div style="flex:1; min-width:180px;">
          <div style="font-weight:700; font-size:0.8rem; color:#0F283C;">Confirm: ${escapeHtml(data.provider_name)}</div>
          <div style="font-size:0.72rem; color:#555;">${escapeHtml(data.item_summary)} &bull; <strong>₹${Number(data.total_inr).toLocaleString("en-IN")} INR</strong> (${estLabel})</div>
        </div>
        <div style="display:flex; gap:6px;">
          <button type="button" onclick="confirmInlineHitlBooking('${cardId}', '${escapeForAttr(data.confirmation_id)}', '${escapeForAttr(payload.deep_link_url || payload.portal_url || "")}')"
            style="background:#27AE60; color:#FFF; border:none; border-radius:5px; padding:5px 10px; font-size:0.72rem; font-weight:700; cursor:pointer;">
            ✅ Confirm Hold
          </button>
          <button type="button" onclick="restoreInlineHitlCard('${cardId}')"
            style="background:#E2D9CC; color:#333; border:none; border-radius:5px; padding:5px 9px; font-size:0.72rem; cursor:pointer;">
            Cancel
          </button>
        </div>
      </div>
    `;
  } catch (err) {
    card.innerHTML = `<div style="color:#B71C1C; font-size:0.78rem;">Network error preparing confirmation. <button type="button" onclick="restoreInlineHitlCard('${cardId}')" style="margin-left:8px; padding:2px 7px; font-size:0.7rem; cursor:pointer;">Retry</button></div>`;
  }
}

async function confirmInlineHitlBooking(cardId, confirmationId, portalUrl) {
  const card = document.getElementById(cardId);
  if (!card) return;
  try {
    const res = await fetch("/api/bookings/confirm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirmation_id: confirmationId, user_confirmed: true })
    });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 401) {
        openAuthModal(
          "Sign in is required before confirming a booking.",
          () => confirmInlineHitlBooking(cardId, confirmationId, portalUrl),
          "Cancel"
        );
        return;
      }
      card.innerHTML = `<div style="color:#B71C1C; font-size:0.78rem; font-weight:600;">⚠️ ${escapeHtml(data.detail || "Confirmation failed.")}</div>`;
      return;
    }
    card.style.background = "#E8F5E9";
    card.style.borderColor = "#27AE60";
    card.innerHTML = `
      <div style="width:100%; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
        <div style="font-size:0.76rem; color:#1B5E20;">
          <strong>✅ Confirmed (${escapeHtml(data.confirmation_id)})</strong> &bull; ${escapeHtml(data.provider_name)} (₹${Number(data.total_inr).toLocaleString("en-IN")} INR)
        </div>
        ${portalUrl ? `<a href="${escapeHtml(portalUrl)}" target="_blank" style="background:#0F283C; color:#FAF7F2; border-radius:5px; padding:4px 9px; font-size:0.72rem; font-weight:700; text-decoration:none;">Checkout &rarr;</a>` : ""}
      </div>
    `;
  } catch (err) {
    card.innerHTML = `<div style="color:#B71C1C; font-size:0.78rem;">Network error confirming booking.</div>`;
  }
}

// Human-in-the-Loop (HITL) Booking Prepare & Confirm Flow
async function prepareHitlBooking(payload) {
  const body = document.getElementById("conciergeModalBody");
  if (!body) return;

  const existing = document.getElementById("hitlBookingBanner");
  if (existing) existing.remove();

  const banner = document.createElement("div");
  banner.id = "hitlBookingBanner";
  banner.style.cssText = "background:#FFF8E7; border:2px solid #C8963E; border-radius:10px; padding:14px 16px; margin-bottom:16px; box-shadow:0 4px 12px rgba(0,0,0,0.08);";
  banner.innerHTML = `<div style="font-size:0.85rem; color:#0F283C; font-weight:600;">Preparing confirmation details...</div>`;
  body.prepend(banner);
  body.scrollTop = 0;

  try {
    const res = await fetch("/api/bookings/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        booking_type: payload.booking_type,
        provider_name: payload.provider_name,
        item_summary: payload.item_summary,
        origin: payload.origin || null,
        destination: payload.destination,
        travelers: 1,
        total_inr: payload.total_inr,
        currency: "INR",
        is_estimated: payload.is_estimated !== false,
        cancellation_policy: payload.cancellation_policy || "Refer to provider terms before final payment."
      })
    });
    const data = await res.json();
    if (!res.ok) {
      banner.innerHTML = `<div style="color:#B71C1C; font-size:0.82rem; font-weight:600;">⚠️ ${escapeHtml(data.detail || "Unable to prepare booking.")}</div>`;
      return;
    }

    const estTag = data.is_estimated ? " (Estimated Benchmark)" : " (Live Verified)";
    banner.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap;">
        <div>
          <div style="font-weight:800; color:#0F283C; font-size:0.95rem;">🛡️ Confirm Your Selection Before Proceeding</div>
          <div style="font-size:0.8rem; color:#333; margin-top:4px;">
            <strong>${escapeHtml(data.provider_name)}</strong> &bull; ${escapeHtml(data.item_summary)}
          </div>
          <div style="font-size:0.75rem; color:#555; margin-top:2px;">
            Destination: <strong>${escapeHtml(data.destination)}</strong> &bull;
            Total: <strong>₹${Number(data.total_inr).toLocaleString("en-IN")} INR</strong>${estTag}
          </div>
          <div style="font-size:0.72rem; color:#666; margin-top:2px;">${escapeHtml(data.cancellation_policy)}</div>
        </div>
        <div style="display:flex; gap:8px; align-items:center;">
          <button type="button" onclick="confirmHitlBooking('${escapeForAttr(data.confirmation_id)}', '${escapeForAttr(payload.portal_url || "")}')"
            style="background:#27AE60; color:#FFF; border:none; padding:7px 14px; border-radius:6px; font-weight:700; font-size:0.78rem; cursor:pointer;">
            Confirm Booking
          </button>
          <button type="button" onclick="document.getElementById('hitlBookingBanner')?.remove()"
            style="background:#E2D9CC; color:#333; border:none; padding:7px 12px; border-radius:6px; font-weight:600; font-size:0.78rem; cursor:pointer;">
            Cancel
          </button>
        </div>
      </div>
    `;
  } catch (err) {
    banner.innerHTML = `<div style="color:#B71C1C; font-size:0.82rem;">Network error preparing booking confirmation.</div>`;
  }
}

async function confirmHitlBooking(confirmationId, portalUrl) {
  const banner = document.getElementById("hitlBookingBanner");
  if (!banner) return;

  try {
    const res = await fetch("/api/bookings/confirm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirmation_id: confirmationId, user_confirmed: true })
    });
    const data = await res.json();
    if (!res.ok) {
      banner.innerHTML = `<div style="color:#B71C1C; font-size:0.82rem; font-weight:600;">⚠️ ${escapeHtml(data.detail || "Confirmation failed.")}</div>`;
      return;
    }

    banner.style.background = "#E8F5E9";
    banner.style.borderColor = "#27AE60";
    banner.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;">
        <div>
          <div style="font-weight:800; color:#1B5E20; font-size:0.92rem;">✅ Booking Confirmed (${escapeHtml(data.confirmation_id)})</div>
          <div style="font-size:0.78rem; color:#2E7D32; margin-top:2px;">
            ${escapeHtml(data.provider_name)} &bull; ₹${Number(data.total_inr).toLocaleString("en-IN")} ${escapeHtml(data.currency)}
          </div>
        </div>
        ${portalUrl ? `
          <a href="${escapeHtml(portalUrl)}" target="_blank" style="background:#0F283C; color:#FAF7F2; font-size:0.76rem; font-weight:700; padding:7px 14px; border-radius:6px; text-decoration:none;">
            Proceed to Official Checkout &rarr;
          </a>
        ` : ""}
      </div>
    `;
  } catch (err) {
    banner.innerHTML = `<div style="color:#B71C1C; font-size:0.82rem;">Network error confirming booking.</div>`;
  }
}

