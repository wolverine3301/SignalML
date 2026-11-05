import { api } from "./api.js";
import { SCREENS } from "./screens/index.js";
import { mountRail, mountTopbar, mountTransport, toast } from "./shell.js";
import { createStore } from "./store.js";
import { createTransport } from "./transport.js";

const store = createStore({
  ctx: null, rigUp: true, queue: null, voices: [], scores: [], labels: null,
  inspectorOpen: true,
});
const transport = createTransport();
const app = { api, store, transport, toast, sessions: {} };

mountTopbar(document.getElementById("topbar"), store);
mountTransport(document.getElementById("transport"), transport, store);
const markActive = mountRail(document.getElementById("rail"), () => current?.id);

// ---- polling: the browser attaches to the rig, it does not own anything on it ---------

async function pollContext() {
  try {
    const ctx = await api.context();
    const checkpointMoved = store.get().ctx?.checkpoint !== ctx.checkpoint;
    store.set({ ctx, rigUp: true });
    if (checkpointMoved) loadLabels();
  } catch (err) {
    if (err.unreachable) store.set({ rigUp: false });
  }
}

async function pollQueue() {
  if (!store.get().rigUp) return;
  try {
    store.set({ queue: await api.queue() });
  } catch (err) {
    // 501 is the honest "not yet", not a failure.
    if (err.status === 501) store.set({ queue: { unavailable: true, reason: err.message } });
  }
}

async function loadLists() {
  const [voices, scores] = await Promise.allSettled([api.voices(), api.scores()]);
  store.set({
    voices: voices.status === "fulfilled" ? voices.value : store.get().voices,
    scores: scores.status === "fulfilled" ? scores.value : store.get().scores,
  });
}

async function loadLabels() {
  try { store.set({ labels: await api.pcaLabels() }); } catch { /* shown as unnamed axes */ }
}

// ---- routing ---------------------------------------------------------------------------

let current = null;
let mounted = null;

function route() {
  const id = location.hash.replace(/^#\/?/, "") || "lab";
  const screen = SCREENS.find((s) => s.id === id) || SCREENS[0];
  if (screen === current) return;
  mounted?.dispose?.();
  current = screen;
  const host = document.getElementById("screen");
  host.replaceChildren();
  mounted = screen.mount(host, app, screen) || {};
  document.title = `${screen.title} · SignalML Studio`;
  markActive();
}
window.addEventListener("hashchange", route);

// ---- keyboard (docs/STUDIO_UI.md §9) -------------------------------------------------

window.addEventListener("keydown", (event) => {
  const t = event.target;
  if (t instanceof HTMLInputElement || t instanceof HTMLSelectElement
      || t instanceof HTMLTextAreaElement) return;
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (mounted?.onKey?.(event)) { event.preventDefault(); return; }
  if (event.key === " " && !(t instanceof HTMLButtonElement)) {
    event.preventDefault();
    transport.toggle();
  } else if (/^[1-9]$/.test(event.key)) {
    transport.select(Number(event.key) - 1);
  } else if (event.key === "l") {
    transport.setLoop(!transport.state.loop);
  } else if (event.key === "i") {
    store.set({ inspectorOpen: !store.get().inspectorOpen });
  }
});

route();
await Promise.all([pollContext(), loadLists(), loadLabels(), pollQueue()]);
setInterval(pollContext, 8000);
setInterval(pollQueue, 5000);
setInterval(loadLists, 30000);
