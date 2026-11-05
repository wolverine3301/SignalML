// The screen registry. A screen is {id, label, title, mount?, soon?}:
//   mount(host, app) -> {dispose?, onKey?(event) -> boolean}   builds the screen
//   soon                                                       placeholder copy until built
// Adding Screens 2, 2½ and 3 is one entry here plus one module - the shell, rail, transport
// and queue need no change. EDIT is one destination covering 2½ and 4 (docs/STUDIO_UI.md §1.2).
import { mountSoon } from "./soon.js";
import { mountVoiceLab } from "./voicelab.js";

export const SCREENS = [
  { id: "lab", label: "LAB", title: "Voice Lab", mount: mountVoiceLab },
  {
    id: "perform", label: "PERFORM", title: "Performance", mount: mountSoon,
    soon: {
      screen: "Screen 2",
      blurb: "Score source, the segment timeline and render history.",
      have: ["GET /api/scores", "GET /api/voices", "GET/POST /api/segments/plan (the cost bar)"],
      waits: "the shared timeline component (build step C) and the P8 renderer for audio",
    },
  },
  {
    id: "edit", label: "EDIT", title: "Targeted repair", mount: mountSoon,
    soon: {
      screen: "Screen 2½",
      blurb: "F0 over mel, comp lanes, freeze / unfreeze. Screen 4 reuses the same timeline.",
      have: ["GET/PUT /api/render/{key}/variance (the repair path's data layer)"],
      waits: "Screen 2's timeline component, plus rendered audio and mel",
    },
  },
  {
    id: "bank", label: "BANK", title: "Bank manager", mount: mountSoon,
    soon: {
      screen: "Screen 3",
      blurb: "Voices as a table: reference phrases, checkpoint pin, guard margin, licence.",
      have: ["GET /api/voices (staleness against the active checkpoint, licence note)"],
      waits: "POST /api/voices/{name}/reproject, which needs a checkpoint",
    },
  },
];
