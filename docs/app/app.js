// Phone side of the hold assistant: install, subscribe to push, show status.

const $ = (id) => document.getElementById(id);
const config = window.HOLD_CONFIG || {};

const STATES = {
  idle: { text: "אין המתנה פעילה", cls: "" },
  learning: { text: "לומד את ההמתנה", cls: "waiting" },
  waiting: { text: "ממתין בשבילך", cls: "waiting" },
  alert: { text: "ייתכן שנציג עלה", cls: "alert" },
  done: { text: "ההמתנה הסתיימה", cls: "" },
};

const isStandalone =
  window.navigator.standalone === true || window.matchMedia("(display-mode: standalone)").matches;

function base64UrlToBytes(text) {
  const padded = (text + "=".repeat((4 - (text.length % 4)) % 4)).replace(/-/g, "+").replace(/_/g, "/");
  return Uint8Array.from(atob(padded), (c) => c.charCodeAt(0));
}

function pairingCode(subscription) {
  const json = JSON.stringify(subscription.toJSON());
  return "HOLD1:" + btoa(unescape(encodeURIComponent(json)));
}

function show(id, visible) {
  $(id).classList.toggle("hidden", !visible);
}

function showError(message) {
  $("connect-error").textContent = message;
  show("connect-error", true);
}

async function currentSubscription() {
  if (!("serviceWorker" in navigator)) return null;
  const registration = await navigator.serviceWorker.ready;
  return registration.pushManager.getSubscription();
}

async function enable() {
  try {
    if (!config.vapidPublicKey) {
      showError("חסר מפתח ציבורי בקובץ ההגדרות. יש להריץ במק את שלב יצירת המפתחות ולפרסם מחדש.");
      return;
    }
    const permission = await Notification.requestPermission();
    if (permission !== "granted") {
      showError("ההתראות לא אושרו. אפשר לאשר בהגדרות של האייפון, תחת התראות.");
      return;
    }
    const registration = await navigator.serviceWorker.ready;
    await registration.pushManager.subscribe({
      userVisibleOnly: true,
      applicationServerKey: base64UrlToBytes(config.vapidPublicKey),
    });
    await renderConnect();
  } catch (error) {
    showError("לא הצלחתי להפעיל התראות: " + error.message);
  }
}

async function copyCode() {
  const subscription = await currentSubscription();
  if (!subscription) return;
  const code = pairingCode(subscription);
  try {
    await navigator.clipboard.writeText(code);
    $("copy").textContent = "הועתק. עכשיו במק.";
  } catch {
    $("code").value = code;
    show("code", true);
    $("code").select();
  }
}

async function renderConnect() {
  if (!isStandalone) {
    show("install", true);
    show("connect", false);
    return;
  }
  show("install", false);
  show("connect", true);
  const subscription = await currentSubscription();
  show("connect-step1", !subscription);
  show("connect-step2", !!subscription);
}

function minutes(seconds) {
  if (seconds == null) return "—";
  const m = Math.floor(seconds / 60);
  return m < 1 ? "פחות מדקה" : m === 1 ? "דקה" : `${m} דקות`;
}

async function renderStatus() {
  let status = null;
  try {
    const cache = await caches.open("hold-status");
    const response = await cache.match("./status.json");
    if (response) status = await response.json();
  } catch {}
  if (!status) return;

  const state = STATES[status.state] || STATES.idle;
  $("state").className = "state " + state.cls;
  $("state-text").textContent = state.text;

  show("details", status.state !== "idle");
  $("elapsed").textContent = minutes(status.elapsed);
  $("position").textContent = status.position ?? "—";
  $("eta").textContent = status.eta_minutes != null ? `${status.eta_minutes} דקות` : "—";

  const options = status.options || [];
  $("options").replaceChildren(...options.map((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    return li;
  }));
  show("options-wrap", options.length > 0);

  const at = new Date(status.receivedAt);
  $("updated").textContent = "עדכון אחרון: " + at.toLocaleTimeString("he-IL", { hour: "2-digit", minute: "2-digit" });
}

async function start() {
  if ("serviceWorker" in navigator) {
    await navigator.serviceWorker.register("sw.js");
    navigator.serviceWorker.addEventListener("message", renderStatus);
  }
  $("enable").addEventListener("click", enable);
  $("copy").addEventListener("click", copyCode);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) renderStatus();
  });
  await renderConnect();
  await renderStatus();
}

start();
