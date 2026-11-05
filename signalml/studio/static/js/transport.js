// One audio context for the whole app (docs/STUDIO_UI.md §1.3).
//
// "There is exactly one now-playing" is what makes position-preserving A/B possible:
// pressing 2 at 3.4 s into candidate 1 lands 3.4 s into candidate 2, because both are
// *sources* behind this one playhead rather than two players each owning a clock.
//
// A source is {key, label(): string, load(ctx): Promise<AudioBuffer>}. Real renders will
// load from GET /api/render/{key}/audio; today only stub candidates provide one.

export function createTransport() {
  let ctx = null;
  let group = [];
  let index = -1;
  let buffer = null;
  let node = null;
  let playing = false;
  let offset = 0; // seconds into the buffer when `startedAt` was taken
  let startedAt = 0;
  let loading = false;
  let loop = true; // on by default: demo phrases and regions are 5-8 s
  const subs = new Set();
  const emit = () => subs.forEach((fn) => fn());

  const audioContext = () => {
    ctx ??= new (window.AudioContext || window.webkitAudioContext)();
    return ctx;
  };

  function position() {
    if (!buffer) return 0;
    if (!playing) return offset;
    const elapsed = audioContext().currentTime - startedAt + offset;
    return loop ? elapsed % buffer.duration : Math.min(elapsed, buffer.duration);
  }

  function stopNode() {
    if (node) {
      node.onended = null;
      try { node.stop(); } catch { /* already stopped */ }
      node.disconnect();
      node = null;
    }
  }

  function startAt(seconds) {
    stopNode();
    const ac = audioContext();
    node = ac.createBufferSource();
    node.buffer = buffer;
    node.loop = loop;
    node.connect(ac.destination);
    node.onended = () => {
      if (!loop && playing) { playing = false; offset = 0; emit(); }
    };
    offset = Math.min(Math.max(seconds, 0), Math.max(buffer.duration - 0.001, 0));
    startedAt = ac.currentTime;
    node.start(0, offset);
    playing = true;
  }

  const api = {
    subscribe(fn) { subs.add(fn); return () => subs.delete(fn); },
    audioContext,
    get state() {
      return {
        group, index, playing, loading, loop,
        duration: buffer ? buffer.duration : 0,
        position: position(),
        buffer,
        source: group[index] || null,
      };
    },

    /** Replace the A/B set. The active source is kept when it is still in the set. */
    setGroup(items, activeKey) {
      group = items;
      index = activeKey == null ? -1 : items.findIndex((s) => s.key === activeKey);
      emit();
    },

    /** Swap to source `i`. Position is held, which is the whole point. */
    async select(i, { play } = {}) {
      const next = group[i];
      if (!next) return;
      const wasPlaying = playing;
      const here = position();
      loading = true;
      index = i;
      emit();
      let loaded;
      try {
        loaded = await next.load(audioContext());
      } finally {
        loading = false;
      }
      if (group[index] !== next) return; // a later select won the race
      buffer = loaded;
      const resume = play ?? wasPlaying;
      const target = buffer.duration ? here % buffer.duration : 0;
      if (resume) {
        if (audioContext().state === "suspended") await audioContext().resume();
        startAt(target);
      } else {
        stopNode();
        playing = false;
        offset = target;
      }
      emit();
    },

    async toggle() {
      if (!buffer) return;
      if (playing) {
        offset = position();
        stopNode();
        playing = false;
      } else {
        if (audioContext().state === "suspended") await audioContext().resume();
        startAt(offset);
      }
      emit();
    },

    seek(fraction) {
      if (!buffer) return;
      const seconds = Math.min(Math.max(fraction, 0), 1) * buffer.duration;
      if (playing) startAt(seconds);
      else offset = seconds;
      emit();
    },

    setLoop(on) {
      loop = on;
      if (node) node.loop = on;
      emit();
    },
  };
  return api;
}
