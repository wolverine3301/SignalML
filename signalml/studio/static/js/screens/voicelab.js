// Screen 1 - Voice Lab (docs/STUDIO_UI.md §4): sampler 300px · tray · inspector 340px.
//
// What is real here: the top-bar context, the voice bank (name collisions, the guard
// threshold), the demo-score list, the cost line and the CLI mirror (GET
// /api/segments/plan), the PCA axis names (GET/PUT /api/pca-labels), the queue state, and
// the two model-dependent verbs - queue a batch (POST /api/render) and save a voice
// (POST /api/voices) - whose 501 answers drive the "needs checkpoint" stub state.
//
// What is stubbed: the candidates themselves. There is no checkpoint, so sampling is
// `stub.js`, every stubbed thing carries a STUB badge, and none of it reaches the server.
import { ApiError } from "../api.js";
import { clear, copyText, fmtDuration, h, svg } from "../dom.js";
import {
  AXIS_COUNT, PHRASES, breed, decimate, randomSeed, renderStubAudio, sampleBatch,
} from "../stub.js";

const DEFAULT_GUARD = 0.79;   // red at/above; docs/STUDIO_UI.md §3.4
const AMBER_BAND = 0.07;      // amber starts at 0.72 for the default threshold
const AXIS_RANGE = 3;
const DETENT = 0.15;
const GUARD_ICON = { green: "✓", amber: "⚠", red: "✕" };

export function mountVoiceLab(host, app) {
  const { api, store, transport, toast } = app;

  // Tray state survives a trip to another screen (the real tray lives on the rig; until it
  // does, the app object holds the stub one).
  const st = (app.sessions.lab ??= {
    temperature: 0.8,
    axes: Array(AXIS_COUNT).fill(0),
    blendA: "", blendB: "", mix: 0.5,
    seed: randomSeed(), batch: 8, scoreId: "",
    candidates: [], idCounter: 1, hadCandidates: false,
    selected: null, parents: [],
    blind: false, blindOrder: [], revealed: new Set(),
    sort: "newest", phrase: "legato",
    plan: null, planError: null,
    notice: null,           // the server's own 501 answer to "queue", shown as a stub state
    saveNotice: null,       // ...and to "save"
    saveName: "", renaming: null,
  });
  for (const c of st.candidates) {  // anything mid-"render" when we left has finished by now
    if (c.phase === "queued" || c.phase === "variance") c.phase = "audible";
  }
  let alive = true;
  const buffers = new Map();
  const timers = new Set();
  const nextId = () => `c-${String(st.idCounter++).padStart(2, "0")}`;

  // ------------------------------------------------------------------ derived facts

  const byId = (id) => st.candidates.find((c) => c.id === id);
  const shelf = () => st.candidates.filter((c) => c.pinned);
  const isBlind = (c) => st.blind && !st.revealed.has(c.id);

  function labelOf(c) {
    if (!isBlind(c)) return c.id;
    const i = st.blindOrder.indexOf(c.id);
    return i < 26 ? String.fromCharCode(65 + i) : `#${i + 1}`;
  }

  /** The guard threshold comes from the bank (profile.json) when a voice records one. */
  function guard() {
    const seen = store.get().voices.map((v) => v.max_cos_train).filter(Number.isFinite);
    return seen.length
      ? { threshold: Math.max(...seen), from: "voices/*/profile.json" }
      : { threshold: DEFAULT_GUARD, from: "default - no voice in the bank records one yet" };
  }
  function guardState(cos) {
    const { threshold } = guard();
    return cos >= threshold ? "red" : cos >= threshold - AMBER_BAND ? "amber" : "green";
  }

  function visible() {
    const list = [...st.candidates];
    if (st.blind) {
      return st.blindOrder.map((id) => list.find((c) => c.id === id)).filter(Boolean);
    }
    if (st.sort === "guard") list.sort((a, b) => a.guard.cos - b.guard.cos);
    else if (st.sort === "rating") list.sort((a, b) => b.rating - a.rating);
    else list.reverse();
    return list;
  }

  /** Breed operates on the shelf: an explicit pick of two, else the first two pinned. */
  function shelfParents() {
    const pinned = shelf();
    const picked = st.parents.map(byId).filter((c) => c && c.pinned);
    return picked.length === 2 ? picked : pinned.slice(0, 2);
  }

  const selectedCandidate = () => byId(st.selected) || null;
  const rigUp = () => store.get().rigUp;
  
  // --------------------------------------------------------------------- audio (stub)

  const itemKey = (c, phrase) => `${c.id}:${phrase}`;
  function abItems() {
    const pinned = shelf();
    let base = pinned.length >= 2 ? pinned
      : visible().filter((c) => c.phase === "audible" || c.phase === "cached");
    base = base.slice(0, 9);
    const sel = selectedCandidate();
    if (sel && !base.includes(sel)) base = [sel, ...base.slice(0, 8)];
    return base.map((c) => ({
      key: itemKey(c, st.phrase),
      candidateId: c.id,
      label: () => `${labelOf(c)} · ${st.phrase}`,
      sub: () => (isBlind(c) ? "blind A/B" : `STUB · seed ${c.seed}`),
      load: async (ac) => {
        const key = itemKey(c, st.phrase);
        if (!buffers.has(key)) {
          buffers.set(key, renderStubAudio(ac, c, st.phrase));
          if (c.phase === "audible") { c.phase = "cached"; renderTray(); }
        }
        return buffers.get(key);
      },
    }));
  }

  async function play(c, phraseId) {
    st.phrase = phraseId;
    st.selected = c.id;
    const items = abItems();
    transport.setGroup(items, itemKey(c, phraseId));
    await transport.select(items.findIndex((i) => i.candidateId === c.id), { play: true });
    renderAll();
  }

  // ------------------------------------------------------------------ candidate verbs

  function advance(c) {
    const later = (ms, fn) => {
      const id = setTimeout(() => { timers.delete(id); if (alive) fn(); }, ms);
      timers.add(id);
    };
    later(450, () => { if (c.phase === "queued") { c.phase = "variance"; renderTray(); } });
    later(1300, () => { if (c.phase === "variance") { c.phase = "audible"; renderAll(); } });
  }

  function admit(newOnes) {
    for (const c of newOnes) {
      st.candidates.push(c);
      st.blindOrder.splice(Math.floor(Math.random() * (st.blindOrder.length + 1)), 0, c.id);
      advance(c);
    }
    st.hadCandidates = true;
    st.selected = newOnes[0]?.id ?? st.selected;
    renderAll();
  }

  function addStub(count) {
    const blendA = byId(st.blendA), blendB = byId(st.blendB);
    admit(sampleBatch({
      nextId, count, seed: st.seed, temperature: st.temperature, axes: st.axes,
      blend: blendA && blendB && blendA !== blendB ? { a: blendA, b: blendB, mix: st.mix } : null,
    }));
    st.seed += count;
    syncSampler();
  }

  function reroll(c) {
    if (!c) return;
    admit(sampleBatch({
      nextId, count: 1, seed: randomSeed(), temperature: c.temperature, axes: c.axes, blend: null,
    }));
  }

  function discard(c) {
    if (!c) return;
    const order = visible();
    const at = order.indexOf(c);
    st.candidates = st.candidates.filter((x) => x !== c);
    st.blindOrder = st.blindOrder.filter((id) => id !== c.id);
    st.parents = st.parents.filter((id) => id !== c.id);
    if (st.blendA === c.id) st.blendA = "";
    if (st.blendB === c.id) st.blendB = "";
    if (st.selected === c.id) {
      const rest = visible();
      st.selected = (rest[Math.min(at, rest.length - 1)] || {}).id ?? null;
    }
    transport.setGroup(abItems(), transport.state.source?.key);
    renderAll();
  }

  function togglePin(c) {
    if (!c) return;
    c.pinned = !c.pinned;
    transport.setGroup(abItems(), transport.state.source?.key);
    renderAll();
  }

  function rate(c, value) {
    c.rating = c.rating === value ? 0 : value;
    st.revealed.add(c.id); // rating reveals a blind candidate
    renderAll();
  }

  function breedShelf() {
    const [a, b] = shelfParents();
    if (!a || !b) return;
    admit(breed(a, b, { nextId, seed: randomSeed() }));
  }

  function setBlind(on) {
    st.blind = on;
    if (on) {
      st.blindOrder = st.candidates.map((c) => c.id).sort(() => Math.random() - 0.5);
      st.revealed = new Set();
    }
    renderAll();
  }

  function move(delta) {
    const order = visible();
    if (!order.length) return;
    const at = Math.max(order.findIndex((c) => c.id === st.selected), 0);
    st.selected = order[Math.min(Math.max(at + delta, 0), order.length - 1)].id;
    renderAll();
    host.querySelector(".vl-card.selected")?.focus();
  }

  // ------------------------------------------------------------------ real API calls

  async function refreshPlan() {
    const score = store.get().scores.find((s) => s.song_id === st.scoreId);
    if (!score) { st.plan = null; st.planError = null; syncSampler(); renderInspector(); return; }
    try {
      st.plan = await api.plan({ score: score.path, seed: st.seed });
      st.planError = null;
    } catch (err) {
      st.plan = null;
      st.planError = err.message;
    }
    syncSampler();
    renderInspector();
  }
  let planTimer = null;
  const schedulePlan = () => { clearTimeout(planTimer); planTimer = setTimeout(refreshPlan, 250); };

  /** A 501 is the server telling us what this verb needs - show that, do not paper over it. */
  function noticeFrom(err, verb) {
    if (err instanceof ApiError && err.status === 501) {
      return { verb, needs: err.body.needs || "renderer", message: err.message };
    }
    if (err instanceof ApiError && err.unreachable) {
      return { verb, needs: "rig", message: "rig unreachable - nothing was sent" };
    }
    return { verb, needs: "error", message: err.message };
  }

  async function queueBatch() {
    const score = store.get().scores.find((s) => s.song_id === st.scoreId);
    try {
      await api.render({
        request: "sample_candidates", count: st.batch, seed: st.seed,
        temperature: st.temperature, axes: st.axes, score: score ? score.path : null,
      });
      toast(`queued ${st.batch}`);
      st.notice = null;
    } catch (err) {
      st.notice = noticeFrom(err, "queue");
    }
    syncSampler();
    renderTray();
  }

  async function saveVoice() {
    const c = selectedCandidate();
    if (!c) return;
    try {
      await api.saveVoice({
        name: st.saveName.trim(),
        candidate: { seed: c.seed, temperature: c.temperature, axes: c.axes },
      });
      toast(`saved ${st.saveName}`);
      st.saveNotice = null;
    } catch (err) {
      st.saveNotice = noticeFrom(err, "save");
    }
    renderInspector();
    renderTray();
  }

  async function renameAxis(index, text) {
    st.renaming = null;
    try {
      store.set({ labels: await api.setPcaLabel(index, text) });
    } catch (err) {
      toast(err.status === 409 ? "needs checkpoint - axes belong to a checkpoint" : err.message);
    }
    syncSampler();
  }

  // ----------------------------------------------------------------------- pieces

  function needsBlock(notice) {
    const title = {
      checkpoint: "NEEDS CHECKPOINT", renderer: "NEEDS RENDERER", rig: "RIG UNREACHABLE",
      error: "ERROR",
    }[notice.needs] || "NOT AVAILABLE";
    return h("div", { class: "needs amber", role: "status" },
      h("span", { class: "stub-badge" }, title),
      h("span", null, `${notice.message}. Nothing was ${notice.verb === "save" ? "saved" : "queued"}.`));
  }

  function guardChip(c) {
    const state = guardState(c.guard.cos);
    const cos = c.guard.cos.toFixed(2);
    const text = state === "red" ? `blocked · ${c.guard.singer}`
      : state === "amber" ? `near ${c.guard.singer}` : `nearest ${c.guard.singer}`;
    return h("span", { class: `guard ${state}`, title: "STUB similarity - not a model output" },
      `${GUARD_ICON[state]} ${cos}`, h("span", { class: "dim" }, ` ${text}`));
  }

  function sparkline(c) {
    const pts = decimate(c.f0[st.phrase], 4);
    const lo = Math.min(...pts), hi = Math.max(...pts);
    const path = pts.map((v, i) => {
      const x = (i / (pts.length - 1)) * 180;
      const y = 26 - ((Math.log2(v) - Math.log2(lo)) / Math.max(Math.log2(hi / lo), 0.01)) * 24;
      return `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`;
    }).join("");
    return svg("svg", { class: "spark", viewBox: "0 0 180 28", preserveAspectRatio: "none",
                        role: "img", "aria-label": `F0 contour, ${st.phrase}` },
      svg("path", { d: path, fill: "none", stroke: "var(--series)", "stroke-width": 1.5,
                    "stroke-linejoin": "round" }));
  }

  function ratingDots(c) {
    return h("span", { class: "rating", role: "radiogroup", "aria-label": "rating" },
      [1, 2, 3, 4, 5].map((n) => h("button", {
        class: `star${n <= c.rating ? " on" : ""}`, "aria-label": `rate ${n}`,
        onclick: (e) => { e.stopPropagation(); rate(c, n); },
      }, "●")));
  }

  function card(c) {
    const hidden = isBlind(c);
    const queuedAt = st.candidates.filter((x) => x.phase === "queued").indexOf(c) + 1;
    const body = [];
    if (c.phase === "queued") {
      body.push(h("div", { class: "phase" }, "queued", hidden ? "" : ` · seed ${c.seed}`,
        ` · #${queuedAt} in queue`));
    } else {
      body.push(c.phase === "variance"
        ? h("span", { class: "guard pending" }, "rendering audio…") : guardChip(c));
      body.push(hidden ? h("div", { class: "spark hidden-blind" }, "hidden in blind mode")
                       : sparkline(c));
    }
    const audible = c.phase === "audible" || c.phase === "cached";
    body.push(h("div", { class: "pills" }, PHRASES.map((p) => h("button", {
      class: `pill-btn${audible && transport.state.source?.key === itemKey(c, p.id) ? " on" : ""}`,
      disabled: !audible, title: audible ? `play ${p.label}` : "available once rendered",
      onclick: (e) => { e.stopPropagation(); play(c, p.id); },
    }, p.label))));

    return h("article", {
      class: `vl-card${c.id === st.selected ? " selected" : ""}${c.pinned ? " pinned" : ""}`,
      tabindex: c.id === st.selected ? 0 : -1, "data-id": c.id,
      "aria-label": `candidate ${labelOf(c)}`,
      onclick: () => { st.selected = c.id; renderAll(); },
    },
      h("header", null,
        h("span", { class: "mono id" }, labelOf(c)),
        h("span", { class: "stub-badge", title: "stand-in: no checkpoint, no model output" }, "STUB"),
        c.phase === "cached" && h("span", { class: "bolt", title: "cached - replay never re-renders" }, "⚡"),
        ratingDots(c),
        h("button", {
          class: `icon${c.pinned ? " on" : ""}`, "aria-pressed": String(c.pinned),
          title: "pin to shelf (p)", onclick: (e) => { e.stopPropagation(); togglePin(c); },
        }, "⚑")),
      ...body,
      h("footer", null,
        h("span", { class: "mono dim" }, hidden ? "· · ·" : `seed ${c.seed} · t ${c.temperature.toFixed(2)}`),
        h("span", { class: "acts" },
          h("button", { class: "icon", title: "reroll same settings (r)",
                        onclick: (e) => { e.stopPropagation(); reroll(c); } }, "↻"),
          h("button", { class: "icon", title: "tweak: load the sampler at this candidate",
                        disabled: hidden,
                        onclick: (e) => { e.stopPropagation(); tweak(c); } }, "✎"),
          h("button", { class: "icon", title: "discard (x)",
                        onclick: (e) => { e.stopPropagation(); discard(c); } }, "✕"))),
    );
  }

  function tweak(c) {
    st.temperature = c.temperature;
    st.axes = [...c.axes];
    st.seed = c.seed;
    syncSampler();
    schedulePlan();
    toast(`sampler loaded at ${c.id}`);
  }

  // ---------------------------------------------------------------------- sampler

  const sampler = h("aside", { class: "vl-sampler", "aria-label": "Sampler" });
  const refs = {};

  function buildSampler() {
    refs.tempVal = h("span", { class: "mono" });
    refs.temp = h("input", {
      type: "range", min: 0.2, max: 1.5, step: 0.05, "aria-label": "temperature",
      oninput: (e) => { st.temperature = +e.target.value; syncSampler(); },
    });
    sampler.append(
      h("section", null,
        h("h3", null, "Temperature ", refs.tempVal),
        refs.temp,
        h("div", { class: "scale" }, h("span", null, "safe / averaged"), h("span", null, "distinctive / risky"))),
    );

    refs.axisNote = h("p", { class: "hint" });
    refs.axes = [];
    const axesBox = h("div", { class: "axes" });
    for (let i = 0; i < AXIS_COUNT; i++) {
      const name = h("span", { class: "axis-name" });
      const value = h("span", { class: "mono axis-val" });
      const pencil = h("button", {
        class: "icon", "aria-label": `rename axis ${i + 1}`,
        onclick: () => { st.renaming = i; syncSampler(); host.querySelector(".axis-edit")?.focus(); },
      }, "✎");
      const input = h("input", {
        type: "range", min: -AXIS_RANGE, max: AXIS_RANGE, step: 0.05,
        "aria-label": `axis ${i + 1}`,
        oninput: (e) => {
          let v = +e.target.value;
          if (Math.abs(v) < DETENT) { v = 0; e.target.value = 0; } // centre-detented
          st.axes[i] = v;
          syncSampler();
        },
      });
      const row = h("div", { class: "axis" }, h("div", { class: "axis-head" }, name, value, pencil), input);
      refs.axes.push({ row, name, value, pencil, input });
      axesBox.append(row);
    }
    sampler.append(h("section", null,
      h("h3", null, "Axes ", h("span", { class: "stub-badge" }, "STUB")), refs.axisNote, axesBox));

    refs.selA = h("select", { "aria-label": "blend A", onchange: (e) => { st.blendA = e.target.value; syncSampler(); } });
    refs.selB = h("select", { "aria-label": "blend B", onchange: (e) => { st.blendB = e.target.value; syncSampler(); } });
    refs.mix = h("input", {
      type: "range", min: 0, max: 1, step: 0.05, "aria-label": "blend mix",
      oninput: (e) => { st.mix = +e.target.value; syncSampler(); },
    });
    refs.mixVal = h("span", { class: "mono dim" });
    sampler.append(h("section", null,
      h("h3", null, "Blend"),
      h("div", { class: "blend" }, h("label", null, "A", refs.selA), h("label", null, "B", refs.selB)),
      refs.mix, refs.mixVal));

    refs.seed = h("input", {
      type: "number", min: 0, "aria-label": "seed", class: "mono",
      oninput: (e) => { st.seed = Math.max(0, Math.floor(+e.target.value || 0)); schedulePlan(); syncSampler(false); },
    });
    refs.batch = h("input", {
      type: "number", min: 1, max: 32, "aria-label": "batch count", class: "mono",
      oninput: (e) => { st.batch = Math.min(32, Math.max(1, Math.floor(+e.target.value || 1))); syncSampler(false); },
    });
    refs.score = h("select", {
      "aria-label": "demo score",
      onchange: (e) => { st.scoreId = e.target.value; refreshPlan(); },
    });
    refs.cost = h("p", { class: "cost" });
    refs.queue = h("button", { class: "primary", onclick: queueBatch });
    refs.stubAdd = h("button", { class: "ghost", onclick: () => addStub(8) },
      "Add 8 stub candidates ", h("span", { class: "stub-badge" }, "UI PREVIEW"));
    refs.notice = h("div");
    sampler.append(h("section", { class: "pinned-bottom" },
      h("div", { class: "seedrow" },
        h("label", null, "seed", refs.seed),
        h("button", { class: "icon", title: "new random seed", "aria-label": "reroll seed",
                      onclick: () => { st.seed = randomSeed(); syncSampler(); schedulePlan(); } }, "⟳"),
        h("label", null, "batch", refs.batch)),
      h("label", { class: "scorepick" }, "demo score", refs.score),
      refs.cost, refs.queue, refs.notice, refs.stubAdd));
  }

  function syncSampler() {
    if (!alive || !refs.temp) return;
    const s = store.get();
    refs.temp.value = st.temperature;
    refs.tempVal.textContent = st.temperature.toFixed(2);

    const labels = s.labels?.labels || {};
    const canName = !!s.ctx?.checkpoint;
    refs.axisNote.textContent = s.ctx?.checkpoint
      ? "Axis names are real and saved per checkpoint; the sliders steer nothing until the renderer exists."
      : "Needs checkpoint: a PCA basis is computed per checkpoint. Sliders are placeholders.";
    refs.axes.forEach((a, i) => {
      const label = labels[String(i)];
      clear(a.name);
      if (st.renaming === i) {
        const input = h("input", {
          class: "axis-edit", maxlength: 40, value: label || "", "aria-label": `name for axis ${i + 1}`,
          onkeydown: (e) => {
            if (e.key === "Enter") renameAxis(i, e.target.value);
            else if (e.key === "Escape") { st.renaming = null; syncSampler(); }
            e.stopPropagation();
          },
          onblur: () => { if (st.renaming === i) { st.renaming = null; syncSampler(); } },
        });
        a.name.append(input);
      } else {
        a.name.className = `axis-name${label ? "" : " unnamed"}`;
        a.name.textContent = label || `axis ${i + 1} · unnamed`;
      }
      a.value.textContent = `${st.axes[i] >= 0 ? "+" : "−"}${Math.abs(st.axes[i]).toFixed(2)}`;
      a.input.value = st.axes[i];
      a.pencil.disabled = !canName;
      a.pencil.title = canName ? "rename (saved beside the checkpoint)"
        : "needs checkpoint - labels belong to a checkpoint's PCA basis";
    });

    for (const [sel, current] of [[refs.selA, st.blendA], [refs.selB, st.blendB]]) {
      clear(sel);
      sel.append(h("option", { value: "" }, "— none —"));
      for (const c of visible()) sel.append(h("option", { value: c.id }, labelOf(c)));
      sel.value = current;
      sel.disabled = st.candidates.length < 2;
    }
    refs.mix.value = st.mix;
    refs.mix.disabled = !(st.blendA && st.blendB);
    refs.mixVal.textContent = st.blendA && st.blendB
      ? `A ${Math.round((1 - st.mix) * 100)}% · B ${Math.round(st.mix * 100)}%`
      : st.candidates.length < 2 ? "needs two candidates" : "pick A and B";

    // Never overwrite a number field the user is typing in.
    if (document.activeElement !== refs.seed) refs.seed.value = st.seed;
    if (document.activeElement !== refs.batch) refs.batch.value = st.batch;
    clear(refs.score);
    refs.score.append(h("option", { value: "" }, s.scores.length ? "— none —" : "no scores in this data root"));
    for (const sc of s.scores) {
      refs.score.append(h("option", { value: sc.song_id },
        `${sc.song_id} · ${sc.song || sc.singer || "untitled"} · ${sc.segments} phr`));
    }
    refs.score.value = st.scoreId;
    refs.score.disabled = !s.scores.length;

    refs.cost.textContent = costLine();
    refs.queue.textContent = rigUp() ? priceLabel() : "rig unreachable";
    refs.queue.disabled = !rigUp();
    clear(refs.notice);
    if (st.notice) refs.notice.append(needsBlock(st.notice));
  }

  function priceLabel() {
    const n = st.batch;
    const est = st.plan?.estimate;
    if (!est) return `Queue ${n}`;
    return est.seconds == null
      ? `Queue ${n} · duration unknown`
      : `Queue ${n} · ≈ ${fmtDuration(est.seconds * n)}`;
  }
  function costLine() {
    if (st.planError) return `cost unavailable: ${st.planError}`;
    if (!st.plan) {
      return store.get().scores.length
        ? "Pick a demo score to price a batch. (The demo set itself is still undecided - D11.)"
        : "No score in this data root to price against.";
    }
    const { totals, estimate } = st.plan;
    const each = `${totals.total} demo phrases · ${estimate.audio_sec.toFixed(1)} s of audio each`;
    return estimate.calibrated
      ? `${each} · measured on this rig (${estimate.samples} timed renders)`
      : `${each} · no timed renders yet, so no duration`;
  }

  // ------------------------------------------------------------------------ tray

  const tray = h("section", { class: "vl-tray", "aria-label": "Candidate tray" });
  const trayHeader = h("header", { class: "tray-head" });
  const shelfEl = h("div", { class: "shelf" });
  const grid = h("div", { class: "grid" });
  tray.append(trayHeader, shelfEl, grid);

  function renderTray() {
    if (!alive) return;
    const hadFocus = tray.contains(document.activeElement);
    const n = st.candidates.length;

    clear(trayHeader);
    trayHeader.append(
      h("div", null,
        h("strong", null, `${n} candidate${n === 1 ? "" : "s"}`),
        h("span", { class: "dim" }, " · scratch session, unsaved"),
        n > 0 && h("span", { class: "stub-badge", style: { marginLeft: "8px" } }, "STUB DATA")),
      h("div", { class: "tools" },
        h("button", {
          class: "chip", "aria-pressed": String(st.blind), title: "blind A/B (shift+b)",
          onclick: () => setBlind(!st.blind),
        }, "blind A/B"),
        h("label", { class: "sort" }, "sort",
          h("select", {
            "aria-label": "sort", disabled: st.blind, onchange: (e) => { st.sort = e.target.value; renderTray(); },
          }, [["newest", "newest"], ["guard", "most novel"], ["rating", "rating"]].map(
            ([v, t]) => h("option", { value: v, selected: v === st.sort }, t))))),
    );

    renderShelf();

    clear(grid);
    if (!n) {
      grid.append(emptyState());
    } else {
      visible().forEach((c) => grid.append(card(c)));
    }
    if (hadFocus) grid.querySelector(".vl-card.selected")?.focus();
  }

  function renderShelf() {
    clear(shelfEl);
    const pinned = shelf();
    shelfEl.hidden = !pinned.length;
    if (!pinned.length) return;
    const parents = shelfParents();
    shelfEl.append(h("span", { class: "shelf-label" }, "Shelf"));
    for (const c of pinned) {
      const isParent = parents.includes(c);
      shelfEl.append(h("button", {
        class: `chip shelf-chip${isParent ? " parent" : ""}`, "aria-pressed": String(isParent),
        title: "toggle as a breed parent",
        onclick: () => {
          const cur = shelfParents().map((p) => p.id);
          st.parents = cur.includes(c.id) ? cur.filter((id) => id !== c.id) : [...cur, c.id].slice(-2);
          renderShelf();
        },
      }, labelOf(c)));
    }
    shelfEl.append(h("button", {
      class: "ghost breed", disabled: parents.length < 2, onclick: breedShelf, title: "breed (b)",
    }, parents.length === 2
      ? `Breed ${labelOf(parents[0])} × ${labelOf(parents[1])} → 4 children`
      : "Breed — pin two candidates"));
  }

  function emptyState() {
    const s = store.get();
    const first = !st.hadCandidates && !s.voices.length && !(s.ctx?.counts?.renders > 0);
    return h("div", { class: "tray-empty" },
      h("h2", null, first ? "No voices yet" : "Tray is empty"),
      h("p", null, first
        ? "Sample a batch of candidates, audition them against the demo phrases, keep the ones worth saving."
        : "The sampler is where you left it. Reroll, or change a setting and sample again."),
      h("button", { class: "primary", disabled: !rigUp(), onclick: queueBatch },
        rigUp() ? `Sample ${st.batch} candidates` : "rig unreachable"),
      st.notice && needsBlock(st.notice),
      h("p", { class: "hint mono" },
        `ckpt ${s.ctx?.checkpoint ? s.ctx.checkpoint.slice(0, 8) : "none"} · `
        + `${s.ctx?.audio_profile ?? "?"} · seed ${st.seed}`),
      h("button", { class: "ghost", onclick: () => addStub(8) },
        "Add 8 stub candidates ", h("span", { class: "stub-badge" }, "UI PREVIEW")),
    );
  }

  // -------------------------------------------------------------------- inspector

  const inspector = h("aside", { class: "vl-inspector", "aria-label": "Inspector" });

  function renderInspector() {
    if (!alive) return;
    clear(inspector);
    const c = selectedCandidate();
    const s = store.get();
    if (!c) {
      inspector.append(h("p", { class: "hint" },
        "Select a candidate to see its nearest singers, provenance and the command that reproduces it."));
      inspector.append(cliMirror());
      return;
    }
    const hidden = isBlind(c);
    inspector.append(h("h3", null, labelOf(c), " ", h("span", { class: "stub-badge" }, "STUB")));

    // Nearest singers, with the guard line drawn at its threshold.
    const { threshold, from } = guard();
    const bars = h("div", { class: "bars" });
    for (const n of c.nearest) {
      const state = guardState(n.cos);
      bars.append(h("div", { class: "bar-row" },
        h("span", { class: "mono" }, n.singer),
        h("span", { class: "bar" },
          h("i", { class: state, style: { width: `${n.cos * 100}%` } }),
          h("u", { style: { left: `${threshold * 100}%` }, title: `guard ${threshold}` })),
        h("span", { class: "mono" }, n.cos.toFixed(2))));
    }
    inspector.append(h("section", null, h("h4", null, "Nearest singers"), bars,
      h("p", { class: "hint" }, `guard line ${threshold.toFixed(2)} - ${from}`)));

    const labels = s.labels?.labels || {};
    const axesText = c.axes.map((v, i) =>
      `${labels[String(i)] || `axis ${i + 1}`} ${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`).join(" · ");
    const rows = [
      ["seed", hidden ? "hidden in blind mode" : String(c.seed)],
      ["temperature", hidden ? "hidden" : c.temperature.toFixed(2)],
      ["axes", hidden ? "hidden" : axesText],
      ["checkpoint", s.ctx?.checkpoint || "none pinned"],
      ["profile", s.ctx ? `${s.ctx.audio_profile} · ${s.ctx.sample_rate} Hz` : "?"],
      ["render key", "none - stub candidate, never rendered"],
    ];
    inspector.append(h("section", null, h("h4", null, "Provenance"),
      h("dl", null, rows.flatMap(([k, v]) => [h("dt", null, k), h("dd", { class: "mono" }, v)]))));

    inspector.append(saveSection(c));
    inspector.append(cliMirror());
  }

  function saveSection(c) {
    const state = guardState(c.guard.cos);
    const button = h("button", { class: "primary", onclick: saveVoice }, "Save as voice…");
    const why = h("p", { class: "hint reason" });
    const hint = h("p", { class: "hint" });

    // The gate re-evaluates in place, so typing a name never rebuilds the input under it.
    function gate() {
      const name = st.saveName.trim();
      const reasons = [];
      if (c.phase === "queued" || c.phase === "variance") reasons.push("still rendering");
      if (state === "red") {
        reasons.push(`blocked by the similarity guard (${c.guard.cos.toFixed(2)} to ${c.guard.singer})`
          + " - steer away from that singer: change the temperature or move an axis, then reroll");
      }
      if (!name) reasons.push("name the voice");
      else if (/[\\/]|\.\./.test(name)) reasons.push("a voice name cannot contain path separators");
      else if (store.get().voices.some((v) => v.name === name)) {
        reasons.push(`"${name}" is already in the bank`);
      }
      if (!rigUp()) reasons.push("rig unreachable");
      button.disabled = reasons.length > 0;
      why.textContent = reasons.join(" · ");
      why.hidden = reasons.length === 0;
      hint.textContent = "Saving renders the validation set, re-runs the guard as a hard gate, "
        + `and writes voices/${name || "<name>"}/.`;
    }

    const input = h("input", {
      type: "text", placeholder: "voice name", value: st.saveName, "aria-label": "voice name",
      oninput: (e) => { st.saveName = e.target.value; gate(); },
    });
    gate();
    return h("section", null, h("h4", null, "Save as voice…"), input, button, why, hint,
      st.saveNotice && needsBlock(st.saveNotice));
  }

  function cliMirror() {
    const cli = st.plan?.cli;
    return h("section", { class: "cli" },
      h("h4", null, "CLI mirror"),
      cli
        ? h("div", { class: "cli-box" }, h("code", { class: "mono" }, cli),
            h("button", { class: "chip", onclick: async () => toast(await copyText(cli) ? "copied" : "copy failed") }, "copy"))
        : h("p", { class: "hint" }, st.planError
            ? `plan unavailable: ${st.planError}`
            : "Pick a demo score and the exact `signalml studio plan` command appears here. "
              + "The command comes from the server; the UI never composes one."),
      h("p", { class: "hint" }, "Sampling and saving have no CLI yet - they wait on the voice bank (P7)."));
  }

  // ------------------------------------------------------------------- assembly

  function renderAll() {
    syncSampler();
    renderTray();
    renderInspector();
  }

  function applyLayout() {
    const open = store.get().inspectorOpen;
    host.classList.toggle("no-inspector", !open);
    inspector.hidden = !open;
  }

  host.classList.add("voicelab");
  buildSampler();
  host.append(sampler, tray, inspector);
  applyLayout();
  renderAll();

  // Data arrives asynchronously and keeps changing; follow it.
  let lastScores = null;
  const unsubscribe = store.subscribe(() => {
    const s = store.get();
    if (s.scores !== lastScores) {
      lastScores = s.scores;
      if (!st.scoreId && s.scores.length) { st.scoreId = s.scores[0].song_id; refreshPlan(); }
    }
    applyLayout();
    renderAll();
  });
  const unsubscribeTransport = transport.subscribe(() => {
    // Only the "which pill is lit" state depends on the transport; cheap to redraw.
    if (alive) renderTray();
  });
  if (store.get().scores.length) {
    st.scoreId = store.get().scores[0].song_id;
    lastScores = store.get().scores;
    refreshPlan();
  }

  return {
    dispose() {
      alive = false;
      unsubscribe();
      unsubscribeTransport();
      timers.forEach(clearTimeout);
      clearTimeout(planTimer);
    },
    onKey(event) {
      if (event.key === "ArrowRight") { move(1); return true; }
      if (event.key === "ArrowLeft") { move(-1); return true; }
      if (event.key === "B") { setBlind(!st.blind); return true; }
      const c = selectedCandidate();
      if (event.key === "p") { togglePin(c); return true; }
      if (event.key === "x") { discard(c); return true; }
      if (event.key === "r") { reroll(c); return true; }
      if (event.key === "b") { breedShelf(); return true; }
      return false;
    },
  };
}
