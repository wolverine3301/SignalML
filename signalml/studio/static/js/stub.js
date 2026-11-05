// STUB MODEL RESPONSES - everything in this file stands in for a checkpoint that does not
// exist yet (no model code lives in this package; docs/STUDIO_UI.md §10). Candidates made
// here are labelled STUB wherever they appear and never reach the server: no render key,
// no cache entry, no voice. When P8 lands, the Voice Lab's real path replaces `sampleBatch`
// and `renderStubAudio` and this file can be deleted.
//
// The melodies are invented for the stub and are not any recognisable tune (licensing
// hygiene, docs/STUDIO.md §3). The singer names are invented too.

export const PHRASES = [
  { id: "legato", label: "legato",
    notes: [[62, 2.2], [65, 1.8], [64, 1.6]] },
  { id: "syllabic", label: "syllabic",
    notes: [[67, .4], [69, .4], [67, .4], [64, .4], [62, .4], [64, .4], [67, .4], [69, .4],
            [71, .4], [69, .4], [67, .4], [64, .4]] },
  { id: "range", label: "range",
    notes: [[55, 1], [62, 1], [69, 1], [74, 1], [67, 1], [58, 1]] },
];

export const AXIS_COUNT = 6;
const STUB_SINGERS = ["singer_003", "singer_014", "singer_022", "singer_031", "singer_040",
                      "singer_047", "singer_052"];
const F0_RATE = 100; // frames per second

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const randomSeed = () => Math.floor(Math.random() * 99999);
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
const midiToHz = (m) => 440 * 2 ** ((m - 69) / 12);

function contour(phrase, timbre, rand) {
  const total = phrase.notes.reduce((s, [, d]) => s + d, 0);
  const frames = Math.round(total * F0_RATE);
  const out = new Array(frames);
  let logHz = Math.log2(midiToHz(phrase.notes[0][0]));
  let t0 = 0, n = 0;
  const drift = rand() * 6.28;
  for (let i = 0; i < frames; i++) {
    const t = i / F0_RATE;
    while (n < phrase.notes.length - 1 && t >= t0 + phrase.notes[n][1]) { t0 += phrase.notes[n][1]; n++; }
    const target = Math.log2(midiToHz(phrase.notes[n][0] + timbre.shift));
    logHz += (target - logHz) * 0.12; // portamento into the next note
    const vib = Math.sin(2 * Math.PI * timbre.vibHz * t) * timbre.vibCents / 1200;
    const wander = Math.sin(t * 1.3 + drift) * 0.004 * timbre.wobble;
    out[i] = 2 ** (logHz + vib + wander);
  }
  return out;
}

/** Everything about a stub candidate is a pure function of (seed, temperature, axes). */
export function makeCandidate({ id, seed, temperature, axes, parents = [] }) {
  const rand = mulberry32(seed * 7919 + Math.round(temperature * 1000));
  const r = rand();
  const timbre = {
    shift: axes[0] * 1.2 + (rand() - .5) * temperature,   // semitones
    tilt: clamp(1.4 - axes[1] * .25 + (rand() - .5) * .4, .5, 2.4), // lower = brighter
    vibHz: 4.8 + rand() * 1.6,
    vibCents: 14 + rand() * 40 * temperature,
    wobble: temperature * (0.5 + rand()),
  };
  // Safe/averaged candidates sit closer to the training singers - the same direction the
  // real guard pushes: low temperature -> high cosine.
  const cos = clamp(0.88 - 0.3 * temperature * (0.6 + 0.8 * r), 0.42, 0.9);
  const pool = [...STUB_SINGERS].sort(() => rand() - .5).slice(0, 3);
  const nearest = pool.map((singer, i) => ({
    singer, cos: +(cos - i * (0.03 + rand() * 0.05)).toFixed(2),
  }));
  nearest[0].cos = +cos.toFixed(2);

  const f0 = {};
  for (const phrase of PHRASES) f0[phrase.id] = contour(phrase, timbre, mulberry32(seed + phrase.id.length));
  return {
    id, seed, temperature, axes: [...axes], parents, timbre, nearest, guard: nearest[0], f0,
    phase: "queued", rating: 0, pinned: false, stub: true,
  };
}

export function sampleBatch({ nextId, count, seed, temperature, axes, blend }) {
  const out = [];
  for (let i = 0; i < count; i++) {
    let a = axes;
    let parents = [];
    if (blend && blend.a && blend.b) {
      const jitter = mulberry32(seed + i);
      a = blend.a.axes.map((v, k) => v * (1 - blend.mix) + blend.b.axes[k] * blend.mix
                                      + (jitter() - .5) * .3 * temperature);
      parents = [blend.a.id, blend.b.id];
    }
    out.push(makeCandidate({ id: nextId(), seed: seed + i, temperature, axes: a, parents }));
  }
  return out;
}

export function breed(a, b, { nextId, seed, count = 4 }) {
  return sampleBatch({
    nextId, count, seed,
    temperature: (a.temperature + b.temperature) / 2,
    axes: a.axes, blend: { a, b, mix: .5 },
  });
}

/** Additive synthesis following the F0 contour - enough to hear that A/B holds position. */
export function renderStubAudio(ac, candidate, phraseId) {
  const rate = 22050;
  const f0 = candidate.f0[phraseId];
  const length = Math.floor((f0.length / F0_RATE) * rate);
  const buf = ac.createBuffer(1, length, rate);
  const data = buf.getChannelData(0);
  const harmonics = 12;
  let phase = 0;
  for (let i = 0; i < length; i++) {
    const hz = f0[Math.min(Math.floor((i / rate) * F0_RATE), f0.length - 1)];
    phase += (2 * Math.PI * hz) / rate;
    let s = 0;
    for (let k = 1; k <= harmonics; k++) {
      if (hz * k > rate / 2) break;
      s += Math.sin(phase * k) / k ** candidate.timbre.tilt;
    }
    const edge = Math.min(i, length - i) / (0.03 * rate); // 30 ms fade in/out for the loop seam
    data[i] = 0.25 * s * Math.min(edge, 1);
  }
  return buf;
}

export function decimate(values, every = 5) {
  return values.filter((_, i) => i % every === 0);
}
