import { clear, fmtKhz, fmtTime, h, svg } from "./dom.js";
import { SCREENS } from "./screens/index.js";

// ---- top bar --------------------------------------------------------------------------

export function mountTopbar(el, store) {
  const render = () => {
    const { ctx, rigUp } = store.get();
    el.classList.toggle("dev", !!ctx?.is_dev_profile);
    clear(el);
    el.append(h("div", { class: "brand" }, "SIGNAL", h("b", null, "·"), "ML STUDIO"));

    // Rig identity + DATA_ROOT: a render that is slow because the rig is gone must never
    // look like one that is slow because it is working.
    el.append(h("div", { class: "ctx", title: rigUp ? "rig reachable" : "rig unreachable" },
      h("span", { class: `dot ${rigUp ? "good" : "red"}` }),
      h("span", { class: "mono" }, ctx ? ctx.rig : "rig"),
      !rigUp && h("span", { style: { color: "var(--critical-ink)" } }, "unreachable"),
      ctx && h("span", { class: "path mono dim" }, ctx.data_root),
      ctx && !ctx.data_root_exists && h("span", { class: "pill amber" }, "DATA_ROOT missing"),
    ));

    el.append(h("div", { class: "ctx" },
      h("span", { class: "dim" }, "ckpt"),
      ctx?.checkpoint
        ? h("span", { class: "mono", title: ctx.checkpoint }, ctx.checkpoint.slice(0, 8))
        : h("span", { class: "pill" }, "none pinned"),
    ));
    el.append(h("div", { class: "spacer" }));

    if (ctx) {
      el.append(ctx.is_dev_profile
        ? h("span", { class: "pill amber" },
            `DEV · ${fmtKhz(ctx.sample_rate)} — renders are throwaway`)
        : h("span", { class: "pill good" },
            `${ctx.audio_profile.toUpperCase()} · ${fmtKhz(ctx.sample_rate)}`));
    }
  };
  store.subscribe(render);
  render();
}

// ---- left rail ------------------------------------------------------------------------

const ICONS = {
  lab: "M9 3h6M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3",
  perform: "M4 12h0M8 8v8M12 4v16M16 8v8M20 12h0",
  edit: "M4 7h10M18 7h2M4 17h2M10 17h10M14 5v4M6 15v4",
  bank: "M4 5h16v4H4zM4 11h16v4H4zM4 17h16v2H4z",
};

export function mountRail(el, getActive) {
  clear(el);
  const links = SCREENS.map((s) => {
    const a = h("a", {
      class: `rail-item${s.mount ? "" : " soon"}`, href: `#/${s.id}`,
      title: s.mount ? s.title : `${s.title} — not built yet`,
    }, svg("svg", { viewBox: "0 0 24 24" }, svg("path", { d: ICONS[s.id] })), s.label);
    el.append(a);
    return [s.id, a];
  });
  return () => {
    for (const [id, a] of links) {
      if (id === getActive()) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    }
  };
}

// ---- transport + queue ----------------------------------------------------------------

const PLAY = "M4 2l11 6-11 6z";
const PAUSE = "M3 2h3.5v12H3zM9.5 2H13v12H9.5z";

export function mountTransport(el, transport, store) {
  const playPath = svg("path", { d: PLAY });
  const play = h("button", {
    class: "play-btn", "aria-label": "play / pause (space)", disabled: true,
    onclick: () => transport.toggle(),
  }, svg("svg", { viewBox: "0 0 16 16" }, playPath));
  const title = h("div", { class: "title" }, "nothing loaded");
  const sub = h("div", { class: "sub" }, "one audio context for the whole app");
  const canvas = h("canvas", { width: 600, height: 40 });
  const head = h("div", { class: "head", style: { left: "0%" } });
  const scrub = h("div", {
    class: "scrub is-empty", role: "slider", "aria-label": "playhead",
    onpointerdown: (e) => {
      const box = scrub.getBoundingClientRect();
      transport.seek((e.clientX - box.left) / box.width);
    },
  }, canvas, head);
  const time = h("div", { class: "time" }, "0:00.0");
  const chips = h("div", { class: "ab" });
  const loopBtn = h("button", {
    class: "chip", "aria-pressed": "true", title: "loop (l)",
    onclick: () => transport.setLoop(!transport.state.loop),
  }, "⟲");

  el.append(play, h("div", { class: "now" }, title, sub), scrub, time, chips, loopBtn,
            mountQueueWidget(store));

  let drawnFor = null;
  function drawWave(buffer) {
    if (drawnFor === buffer) return;
    drawnFor = buffer;
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, canvas.width, canvas.height);
    if (!buffer) return;
    const data = buffer.getChannelData(0);
    const step = Math.max(1, Math.floor(data.length / canvas.width));
    let max = 1e-6;
    for (let i = 0; i < data.length; i += 16) max = Math.max(max, Math.abs(data[i]));
    g.fillStyle = "#3987e5";
    for (let x = 0; x < canvas.width; x++) {
      let peak = 0;
      for (let i = x * step; i < Math.min((x + 1) * step, data.length); i += 8) {
        peak = Math.max(peak, Math.abs(data[i]));
      }
      const hgt = (peak / max) * canvas.height * 0.9;
      g.fillRect(x, (canvas.height - hgt) / 2, 1, Math.max(hgt, 1));
    }
  }

  function render() {
    const s = transport.state;
    playPath.setAttribute("d", s.playing ? PAUSE : PLAY);
    play.disabled = !s.buffer;
    scrub.classList.toggle("is-empty", !s.buffer);
    title.textContent = s.source ? s.source.label() : "nothing loaded";
    sub.textContent = s.source
      ? (s.source.sub ? s.source.sub() : "") : "one audio context for the whole app";
    drawWave(s.buffer);
    head.style.left = s.duration ? `${(s.position / s.duration) * 100}%` : "0%";
    time.textContent = s.duration
      ? `${fmtTime(s.position)} / ${fmtTime(s.duration)}` : "0:00.0";
    loopBtn.setAttribute("aria-pressed", String(s.loop));
  }
  function renderChips() {
    const s = transport.state;
    clear(chips);
    if (!s.group.length) return;
    chips.append(h("span", { class: "ab-label" }, "A/B"));
    s.group.slice(0, 9).forEach((src, i) => {
      chips.append(h("button", {
        class: "chip", "aria-pressed": String(i === s.index),
        title: src.label(), "aria-label": `swap to ${src.label()} (${i + 1})`,
        onclick: () => transport.select(i),
      }, String(i + 1)));
    });
  }
  transport.subscribe(() => { render(); renderChips(); });
  const tick = () => { if (transport.state.playing) render(); requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
  render();
}

// Queue states, docs/STUDIO_UI.md §1.4. The queue is server-side on the rig; this widget
// only attaches to it. /api/queue answers 501 until P8, and that is a state of its own.
function queueView({ rigUp, queue }) {
  if (!rigUp) return { dot: "red", label: "rig unreachable · reconnecting" };
  if (!queue || queue.unavailable) return { dot: "", label: "queue · lands with P8" };
  const waiting = queue.waiting ?? 0;
  const eta = queue.eta_sec != null ? ` · ~${Math.round(queue.eta_sec)} s left` : "";
  switch (queue.state) {
    case "idle": return { dot: "good", label: "idle · GPU free" };
    case "working": return { dot: "blue", label: `working · ${waiting} waiting${eta}` };
    case "paused": return { dot: "amber", label: "paused · training holds the GPU" };
    default: return { dot: "", label: "queue · unrecognised state" };
  }
}

function mountQueueWidget(store) {
  const dot = h("span", { class: "dot" });
  const label = h("span");
  const panel = h("div", { class: "queue-panel", hidden: true });
  const btn = h("button", {
    class: "queue-btn", "aria-expanded": "false",
    onclick: () => {
      panel.hidden = !panel.hidden;
      btn.setAttribute("aria-expanded", String(!panel.hidden));
    },
  }, dot, label);
  const root = h("div", { class: "queue" }, btn, panel);

  function render() {
    const s = store.get();
    const view = queueView(s);
    dot.className = `dot ${view.dot}`;
    label.textContent = view.label;
    clear(panel);
    panel.append(h("h3", null, "Render queue"));
    const jobs = s.queue?.jobs || [];
    if (!s.rigUp) {
      panel.append(h("p", null, "The queue survives on the rig; this view is stale until it reconnects."));
    } else if (!s.queue || s.queue.unavailable) {
      panel.append(h("p", null,
        "The queue is server-side and arrives with the renderer in P8. Nothing is queued, "
        + "and nothing is faked here: GET /api/queue answers 501 until then."));
    } else if (!jobs.length) {
      panel.append(h("p", null, "No jobs."));
    }
    for (const job of jobs) {
      panel.append(h("div", { class: "job" },
        h("span", { class: "grow" }, job.label || job.id),
        h("span", { class: "dim" }, job.status || ""),
        // Cancel needs DELETE /api/queue/{id}, which is not shaped yet.
        h("button", { class: "chip", disabled: true, title: "cancel lands with the queue API" }, "✕"),
      ));
    }
  }
  store.subscribe(render);
  render();
  return root;
}

export function toast(message, ms = 3200) {
  const el = h("div", { class: "toast", role: "status" }, message);
  document.body.append(el);
  setTimeout(() => el.remove(), ms);
}
