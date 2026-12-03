import {UndirectedGraph} from "graphology";
import Sigma from "sigma";

const source = globalThis.activationGraph;
const destination = document.getElementById("graph");
const threshold = document.getElementById("threshold");
const site = document.getElementById("site");
const qualification = document.getElementById("proof");
const graph = new UndirectedGraph();

for (const node of source.nodes) {
  const color = node.id.includes("noise") ? "#aa7030" : node.id.includes("rgb") ? "#356c9a"
    : node.id.startsWith("decoder") ? "#8e5b75" : "#297c70";
  graph.addNode(node.id, {x: node.x, y: node.y, label: node.id, color, size: 6, median: node.median});
  const option = document.createElement("option");
  option.value = node.id;
  option.textContent = node.id;
  site.append(option);
}

function edgesAt(cutoff) {
  graph.clearEdges();
  let positive = 0;
  let negative = 0;
  for (const [from, to, correlation] of source.edges) {
    if (Math.abs(correlation) < cutoff) continue;
    if (correlation >= 0) positive += 1;
    else negative += 1;
    graph.addUndirectedEdgeWithKey(from + "/" + to, from, to, {
      correlation, weight: Math.abs(correlation), color: correlation >= 0 ? "#438f84" : "#bd7969",
      size: 1.5 * Math.abs(correlation),
    });
  }
  let degrees = 0;
  graph.forEachNode((node) => { degrees += graph.degree(node); });
  if (degrees !== 2 * graph.size || graph.size !== source.expected_counts[String(cutoff)]) {
    throw new Error("Measured edge and degree counts disagree.");
  }
  return {nodes: graph.order, edges: graph.size, degree_sum: degrees, positive, negative};
}

function readNode(node) {
  const weight = graph.edges(node).reduce((sum, edge) => sum + graph.getEdgeAttribute(edge, "weight"), 0);
  const size = new Intl.NumberFormat("fr", {maximumSignificantDigits: 4});
  document.getElementById("node-info").textContent = node + " · degré " + graph.degree(node) +
    " · somme de |r| " + size.format(weight) +
    " · variation médiane RMS " + size.format(graph.getNodeAttribute(node, "median"));
}
function selectedGraph() {
  const counts = edgesAt(Number(threshold.value));
  document.getElementById("counts").textContent = counts.nodes + " sites · " + counts.edges +
    " arêtes (" + counts.positive + " positives, " + counts.negative + " négatives)";
  readNode(site.value);
}
function webgl() {
  for (const canvas of destination.querySelectorAll("canvas")) {
    const context = canvas.getContext("webgl2");
    if (context && !context.isContextLost()) {
      const info = context.getExtension("WEBGL_debug_renderer_info");
      return {width: canvas.width, height: canvas.height,
        api: context.getParameter(context.VERSION),
        renderer: info ? context.getParameter(info.UNMASKED_RENDERER_WEBGL) : context.getParameter(context.RENDERER)};
    }
  }
  return null;
}
try {
  const check = Object.fromEntries(source.thresholds.map((value) => [String(value), edgesAt(value)]));
  selectedGraph();
  const renderer = new Sigma(graph, destination, {settings: {renderLabels: true, enableEdgeEvents: false}});
  renderer.on("clickNode", ({node}) => { site.value = node; readNode(node); });
  site.addEventListener("change", () => readNode(site.value));
  threshold.addEventListener("change", () => {selectedGraph(); renderer.refresh();});
  renderer.once("afterRender", () => {
    const context = webgl();
    const observed = source.nodes.map((node) => renderer.getNodeDisplayData(node.id));
    const valid = context && context.width > 0 && context.height > 0 &&
      observed.every((node) => node && Number.isFinite(node.x) && Number.isFinite(node.y));
    qualification.textContent = JSON.stringify({
      status: valid ? "validated" : "invalid", graph: check, renderer: context,
      original_checkpoint_sha256: source.checkpoint_sha256, observations_sha256: source.observations_sha256,
      default_threshold: Number(threshold.value), rendered_nodes_with_finite_positions: observed.filter(Boolean).length,
      measured_observations: source.pair_ids.length, graph_type: graph.type, undefined_pairs: source.undefined_pairs,
      choice_details: document.getElementById("node-info").textContent,
    });
  });
  renderer.refresh();
} catch (error) {
  qualification.textContent = JSON.stringify({status: "error", message: error.message});
  throw error;
}
