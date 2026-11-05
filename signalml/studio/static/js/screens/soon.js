import { h } from "../dom.js";

// Placeholder for screens a later session builds. It names what the API already offers so
// the next session starts from a map instead of a blank page.
export function mountSoon(host, app, spec) {
  const { soon, title } = spec;
  host.append(h("section", { class: "placeholder" },
    h("h1", null, `${title} `, h("span", { class: "stub-badge" }, "NOT BUILT YET")),
    h("p", null, `${soon.screen}: ${soon.blurb}`),
    h("p", null, h("b", null, "Already served: "), soon.have.join(" · ")),
    h("p", null, h("b", null, "Waiting on: "), soon.waits, "."),
    h("p", { class: "dim" }, "docs/STUDIO_UI.md §13 has the build order."),
  ));
  return {};
}
