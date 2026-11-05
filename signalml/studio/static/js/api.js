// The only module that talks to the server. Every verb the UI uses is listed here, so
// "which API does this screen drive?" is one file to read.

export class ApiError extends Error {
  constructor(status, body, message) {
    super(message || (body && body.error) || `HTTP ${status}`);
    this.status = status;
    this.body = body || {};
    // status 0 = the request never got an answer: the rig is unreachable.
    this.unreachable = status === 0;
  }
}

async function request(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
    });
  } catch (err) {
    throw new ApiError(0, null, `rig unreachable (${err.message})`);
  }
  let data = null;
  try { data = await response.json(); } catch { /* an empty or non-JSON body */ }
  if (!response.ok) throw new ApiError(response.status, data);
  return data;
}

const query = (params) =>
  new URLSearchParams(Object.entries(params).filter(([, v]) => v != null && v !== "")).toString();

export const api = {
  // ---- model-free, served today
  context: () => request("GET", "/api/context"),
  scores: () => request("GET", "/api/scores"),
  voices: () => request("GET", "/api/voices"),
  queue: () => request("GET", "/api/queue"), // 501 until P8 - callers treat that as a state
  plan: (params) => request("GET", `/api/segments/plan?${query(params)}`),
  pcaLabels: () => request("GET", "/api/pca-labels"),
  setPcaLabel: (axis, label) => request("PUT", "/api/pca-labels", { axis, label }),

  // ---- shaped, model-dependent: the server answers 501 {needs: "checkpoint" | "renderer"}
  // The request bodies are provisional - docs/STUDIO_UI.md §10 only fixes the verbs.
  render: (request_) => request("POST", "/api/render", request_),
  saveVoice: (request_) => request("POST", "/api/voices", request_),
  reproject: (name) => request("POST", `/api/voices/${encodeURIComponent(name)}/reproject`, {}),
};
