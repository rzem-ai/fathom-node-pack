// Fathom's node pack in ComfyUI's own screens (FTH-217): Settings > Fathom shows, read-only, each Fathom the pack holds a
// Pack config from, by its label, and whether its credential works; Fathom Save shows how many results it sent.
// The pack's `GET /fathom/nodes/access` answers labels and yes or no alone, never an address or a credential.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const READOUT = "/fathom/nodes/access";

function line(text, colour) {
  const row = document.createElement("div");
  row.textContent = text;
  if (colour) row.style.color = colour;
  return row;
}

async function fill(box) {
  box.replaceChildren(line("Asking each Fathom..."));
  let answer;
  try {
    const response = await api.fetchApi(READOUT);
    answer = await response.json();
  } catch {
    box.replaceChildren(line("The pack did not answer, so this ComfyUI cannot say which Fathoms it reaches."));
    return;
  }
  const fathoms = Array.isArray(answer?.fathoms) ? answer.fathoms : [];
  if (fathoms.length === 0) {
    box.replaceChildren(line("No Fathom has sent this ComfyUI a Pack config: pair it in Fathom's Settings > Connections."));
    return;
  }
  box.replaceChildren(
    ...fathoms.map((fathom) =>
      fathom.works
        ? line(`${fathom.label}: connected`, "var(--p-green-400, #4ade80)")
        : line(`${fathom.label}: not connected. ${fathom.sentence ?? ""}`.trim(), "var(--p-red-400, #f87171)"),
    ),
  );
}

// A setting with no value of its own: its renderer draws the readout and offers nothing to change.
function readout() {
  const box = document.createElement("div");
  box.style.display = "flex";
  box.style.flexDirection = "column";
  box.style.gap = "4px";
  void fill(box);
  return box;
}

app.registerExtension({
  name: "Fathom.NodePack",
  settings: [
    {
      id: "Fathom.Access.Fathoms",
      category: ["Fathom", "Access", "Fathoms"],
      name: "Fathoms this pack reaches",
      tooltip: "Read-only. Each Fathom this ComfyUI holds a Pack config from, and whether its pack credential works now.",
      type: readout,
      defaultValue: null,
    },
  ],
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== "FathomSave") return;
    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      executed?.apply(this, arguments);
      const sent = message?.fathom_sent?.[0];
      if (!sent) return;
      const text = `Sent ${sent.sent} result${sent.sent === 1 ? "" : "s"} to ${sent.fathom}`;
      let shown = this.widgets?.find((widget) => widget.name === "sent");
      if (!shown) {
        shown = this.addWidget("text", "sent", text, () => {}, { serialize: false });
        shown.serialize = false;
        shown.disabled = true;
      }
      shown.value = text;
      this.setDirtyCanvas?.(true, true);
    };
  },
});
