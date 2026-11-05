// A deliberately small observable. App-wide facts that come from the server live here;
// per-screen UI state (selection, blind mode, playhead) stays in the screen.

export function createStore(initial) {
  let state = { ...initial };
  const subs = new Set();
  return {
    get: () => state,
    set(patch) {
      // Polling re-sets the same facts every few seconds; notifying for those would
      // rebuild open dropdowns and drop focus, so only a real change is announced.
      const changed = Object.keys(patch).some(
        (k) => state[k] !== patch[k] && JSON.stringify(state[k]) !== JSON.stringify(patch[k]));
      if (!changed) return;
      state = { ...state, ...patch };
      for (const fn of subs) fn(state, patch);
    },
    subscribe(fn) {
      subs.add(fn);
      return () => subs.delete(fn);
    },
  };
}
