"use strict";

const data = JSON.parse(document.getElementById("atlas-data").textContent);
const byId = (id) => document.getElementById(id);
const nodes = new Map(data.nodes.map((node) => [node.id, node]));
const populations = new Map((data.populations ?? []).map((population) => [population.id, population]));
const evidence = new Map((data.artifacts ?? []).map((artifact) => [artifact.id, artifact]));
const metricsByObject = new Map();
for (const metric of data.metrics) {
  if (!metricsByObject.has(metric.object_id)) metricsByObject.set(metric.object_id, []);
  metricsByObject.get(metric.object_id).push(metric);
}
const unitKinds = new Set(["channel", "head", "mlp_unit", "token", "pixel"]);
const typeLabels = {
  architecture: "Architecture",
  similarity: "Similarité",
  sensitivity: "Sensibilité",
  intervention: "Intervention",
};
const proofLabels = { synthetic: "Synthétique", observed: "Observé", reference: "Référence" };
const checkpointLabel = (node) => node.checkpoint_sha256?.slice(0, 12) ?? "empreinte indisponible";
const modelKey = (node) => JSON.stringify([node.model_id, node.checkpoint_sha256 ?? ""]);
const models = [...new Map(data.nodes.map((node) => [modelKey(node), {
  key: modelKey(node), label: `${node.model_id} · ${checkpointLabel(node)}`,
}])).values()];
const elements = ["model", "population", "layer", "group", "channel", "graph"];
const scatterPoints = [];
const rowLimit = 150;
const number = new Intl.NumberFormat("fr", { maximumSignificantDigits: 6 });

function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function valueText(value) {
  if (value === null || value === undefined) return "Non mesuré";
  return number.format(value);
}

function populationText(id) {
  const population = populations.get(id);
  return population
    ? [population.dataset, population.stratum, population.label].filter(Boolean).join(" · ")
    : id;
}

function setOptions(select, options, emptyText) {
  const previous = select.value;
  select.replaceChildren(...options.map(({ key, label }) => {
    const option = element("option", label);
    option.value = key;
    return option;
  }));
  if (!options.length) {
    const placeholder = element("option", emptyText);
    placeholder.value = "";
    select.append(placeholder);
  }
  select.disabled = !options.length;
  if (options.some(({key}) => key === previous)) select.value = previous;
}

function rowsFor(node) {
  const id = byId("population").value;
  return (metricsByObject.get(node.id) ?? []).filter((metric) => metric.population_id === id);
}

function measures(node) {
  const metrics = rowsFor(node);
  const result = {};
  for (const category of ["activity", "centrality", "intervention"]) {
    const batch = metrics.filter((metric) => metric.category === category);
    if (batch.length === 1) result[category] = batch[0];
  }
  return result;
}

function positionLabel(node) {
  return node.unit_index === null || node.unit_index === undefined ? node.module_path
    : `${node.module_path} · ${unitLabel(node)}`;
}

function unitLabel(node) {
  const key = {channel: "Canal", head: "Tête", mlp_unit: "Unité", token: "Token", pixel: "Pixel"}[node.kind];
  if (node.unit_index === null || node.unit_index === undefined) return node.kind;
  return `${key ?? node.kind} ${node.unit_index} · appel ${node.call_index ?? "?"}`;
}

function paperTable(headers, rows) {
  const table = element("table");
  const head = table.createTHead().insertRow();
  for (const title of headers) {
    const cell = element("th", title);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    for (const item of row) {
      const cell = line.insertCell();
      if (item instanceof Node) cell.append(item);
      else cell.textContent = item;
    }
  }
  return table;
}

function proofLinks(ids) {
  const ul = element("ul");
  for (const id of new Set(ids)) {
    const proof = evidence.get(id);
    if (!proof) continue;
    const li = element("li");
    const link = element("a", proof.id);
    if (proof.href) link.href = proof.href;
    link.title = proof.sha256;
    link.target = "_blank";
    link.rel = "noopener";
    li.append(link, ` · ${proofLabels[proof.provenance] ?? proof.provenance}`);
    ul.append(li);
  }
  return ul;
}

function canvasContext(canvas, width, height) {
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const context = canvas.getContext("2d");
  context.scale(scale, scale);
  return context;
}

function drawScatter(rows, selected) {
  const canvas = byId("scatter");
  const width = canvas.clientWidth;
  const height = 270;
  const context = canvasContext(canvas, width, height);
  canvas.style.height = `${height}px`;
  scatterPoints.length = 0;
  const available = rows.filter((row) => Number.isFinite(row.activity?.value) && Number.isFinite(row.centrality?.value));
  if (!available.length) {
    canvas.hidden = true;
    byId("chart-context").textContent = "Nuage de points indisponible pour cette couche et cette population.";
    return;
  }
  canvas.hidden = false;
  const [abscissa, ordinate] = ["activity", "centrality"].map((category) => {
    const values = available.map((row) => row[category].value);
    let min = Math.min(0, ...values);
    let max = Math.max(0, ...values);
    if (min === max) max = min + 1;
    return { min, max, label: available[0][category].name };
  });
  const left = 64;
  const top = 14;
  const right = width - 23;
  const bottom = height - 55;
  context.font = "11px system-ui";
  for (let tick = 0; tick <= 4; tick += 1) {
    const x = left + tick * (right - left) / 4;
    const y = bottom - tick * (bottom - top) / 4;
    context.strokeStyle = "#ced8d1";
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(right, y);
    context.moveTo(x, top);
    context.lineTo(x, bottom);
    context.stroke();
    context.fillStyle = "#4c6160";
    context.textAlign = "right";
    context.fillText(number.format(ordinate.min + tick * (ordinate.max - ordinate.min) / 4), left - 6, y + 3);
    context.textAlign = "center";
    context.fillText(number.format(abscissa.min + tick * (abscissa.max - abscissa.min) / 4), x, bottom + 16);
  }
  for (const row of available) {
    const x = left + (row.activity.value - abscissa.min) / (abscissa.max - abscissa.min) * (right - left);
    const y = bottom - (row.centrality.value - ordinate.min) / (ordinate.max - ordinate.min) * (bottom - top);
    scatterPoints.push({ x, y, row });
    context.beginPath();
    context.arc(x, y, row.node.id === selected ? 8 : 5, 0, Math.PI * 2);
    context.fillStyle = row.node.id === selected ? "#bf6728" : "#11675f";
    context.fill();
  }
  context.fillStyle = "#162f30";
  context.font = "12px system-ui";
  context.textAlign = "center";
  context.fillText(`${abscissa.label} (${available[0].activity.unit})`, (left + right) / 2, height - 10);
  byId("chart-context").textContent = `${proofLabels[data.provenance]} · Verticale · ${ordinate.label} (${available[0].centrality.unit})`;
}

function drawMap(card, limit) {
  const container = element("div", "", "spatial-group");
  const canvas = element("canvas");
  const size = 144;
  canvas.width = size;
  canvas.height = size;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `Carte signée pour l’observation ${card.sample_id}`);
  const context = canvas.getContext("2d");
  const dy = size / card.values.length;
  const dx = size / card.values[0].length;
  card.values.forEach((line, y) => line.forEach((value, x) => {
    const strength = limit ? Math.abs(value) / limit : 0;
    const target = value < 0 ? [45, 96, 147] : [175, 67, 40];
    const tint = target.map((channel) => Math.round(246 + (channel - 246) * strength));
    context.fillStyle = `rgb(${tint.join(",")})`;
    context.fillRect(x * dx, y * dy, dx + 0.25, dy + 0.25);
  }));
  const text = element("div");
  text.append(element("h3", "Carte signée"), element("p", `${proofLabels[data.provenance]} · Observation ${card.sample_id}`, "meta"),
    element("p", `Échelle commune de ±${valueText(limit)} ${card.unit} dans cette couche. Bleu négatif, ocre positif.`, "meta"));
  container.append(canvas, text);
  return container;
}

function showChannel(node, units) {
  const area = byId("details");
  const mapArea = byId("spatial");
  const proofArea = byId("evidence");
  area.replaceChildren();
  mapArea.replaceChildren();
  proofArea.replaceChildren();
  byId("channel-context").textContent = node
    ? `${node.module_path} · ${unitLabel(node)}`
    : "Aucun canal dans cette sélection.";

  const scopeNodes = node ? [node] : [];
  for (const item of data.nodes) {
    if (item.kind === "module" && modelKey(item) === byId("model").value && item.module_path === byId("layer").value) {
      scopeNodes.push(item);
    }
  }
  const sortedMetrics = scopeNodes.flatMap(rowsFor);
  if (!sortedMetrics.length) area.append(element("p", "Aucune mesure disponible pour cette sélection.", "empty"));
  const stats = element("div", "", "stat-grid");
  for (const row of sortedMetrics) {
    const card = element("div", "", "stat");
    card.title = `${row.definition} · ${populationText(row.population_id)}`;
    card.append(element("p", row.name, "metric-name"),
      element("p", `${valueText(row.value)}${row.value !== null ? ` ${row.unit}` : ""}`, "metric-value"));
    stats.append(card);
  }
  if (stats.hasChildNodes()) area.append(stats);

  const comparisons = sortedMetrics.filter((row) => row.comparison).map(({comparison}) => comparison);
  if (comparisons.length) {
    const section = element("div", "", "comparison");
    const values = comparisons.flatMap(({before, after, before_label, after_label}) => [
      [before_label ?? "Avant", valueText(before)], [after_label ?? "Après", valueText(after)],
    ]);
    section.append(element("h3", "Avant et après"), paperTable(["Mesure", "Valeur"], values));
    area.append(section);
  }
  const ids = new Set(units.map((item) => item.id));
  const cards = (data.cards ?? []).filter((card) => ids.has(card.object_id) && card.population_id === byId("population").value);
  const selectedCard = cards.find((card) => card.object_id === node?.id);
  if (selectedCard) {
    let limit = 0;
    for (const card of cards.filter((item) => item.unit === selectedCard.unit)) {
      for (const line of card.values) {
        for (const value of line) limit = Math.max(limit, Math.abs(value));
      }
    }
    mapArea.append(drawMap(selectedCard, limit));
  } else if (node) {
    mapArea.append(element("p", "Aucune carte spatiale exportée pour ce canal.", "empty"));
  }
  if (node) {
    proofArea.append(element("p", `Empreinte du checkpoint · ${node.checkpoint_sha256 ?? "indisponible"}`, "meta"));
    proofArea.append(element("p", `Tenseur ${node.tensor_name ?? "non renseigné"} · axe ${node.axis ?? "non renseigné"}`, "meta"));
  }
  for (const row of sortedMetrics) {
    const box = element("div", "", "metric-definition");
    box.append(element("h3", row.name), element("p", row.definition),
      element("p", `${populationText(row.population_id)} · ${row.run_id} · ${proofLabels[row.provenance]}`, "meta"));
    if (row.normalization) box.append(element("p", `Normalisation · ${row.normalization}`, "meta"));
    if (row.uncertainty?.reason) box.append(element("p", row.uncertainty.reason, "meta"));
    if (row.uncertainty?.interval) box.append(element("p", `Intervalle · ${JSON.stringify(row.uncertainty)}`, "meta"));
    box.append(proofLinks(row.evidence_ids));
    proofArea.append(box);
  }
  if (selectedCard?.evidence_ids?.length) proofArea.append(proofLinks(selectedCard.evidence_ids));
}

function showGraph(graph) {
  const detail = byId("graph-detail");
  detail.replaceChildren();
  if (!graph) {
    byId("graph-context").textContent = "Aucun graphe pour cette population et ce modèle.";
    return;
  }
  const typed = graph.directed ? "Orienté" : "Non orienté";
  byId("graph-context").textContent = [typed, graph.node_granularity, populationText(graph.population_id)].filter(Boolean).join(" · ");
  detail.append(element("p", graph.construction.description ?? JSON.stringify(graph.construction)),
    element("p", `${graph.weight_meaning}${graph.signed ? " · Valeurs signées" : ""}`, "meta"));
  if (graph.threshold_policy) detail.append(element("p", `Seuil · ${JSON.stringify(graph.threshold_policy)}`, "meta"));
  const edges = graph.edges ?? [];
  if (!edges.length) detail.append(element("p", "Aucune arête fournie pour ce graphe.", "empty"));
  if (edges.length) drawGraph(detail, graph);
  const body = edges.slice(0, rowLimit).map((edge) => [
    positionLabel(nodes.get(edge.source)), positionLabel(nodes.get(edge.target)), edge.weight === null ? "—" : valueText(edge.weight),
  ]);
  if (body.length) {
    const wrap = element("div", "", "table-wrap");
    wrap.append(paperTable(["Source", "Cible", "Poids"], body));
    detail.append(wrap);
  }
  if (edges.length > rowLimit) detail.append(element("p", `${rowLimit} arêtes affichées sur ${edges.length}. Le fichier de preuves contient la table complète.`, "meta"));
  const vertexIds = graph.node_ids ?? [];
  if (vertexIds.length) {
    const seen = new Set(edges.flatMap((edge) => [edge.source, edge.target]));
    const isolated = vertexIds.filter((id) => !seen.has(id));
    if (isolated.length) {
      detail.append(element("p", `Nœuds sans arête (${isolated.length}) · ${isolated.slice(0, 12).map((id) => positionLabel(nodes.get(id))).join(", ")}`, "meta"));
    }
  }
  detail.append(proofLinks(graph.evidence_ids));
}

function drawGraph(container, graph) {
  const grouped = graph.kind === "similarity";
  const vertexIds = [...new Set([...(graph.node_ids ?? []), ...graph.edges.flatMap((edge) => [edge.source, edge.target])])]
    .filter((id) => !grouped || nodes.get(id).module_path === byId("layer").value);
  if (vertexIds.length < 2 || vertexIds.length > 16) return;
  const canvas = element("canvas", "", "graph-plot");
  canvas.setAttribute("role", "img");
  const scope = grouped ? ` · ${byId("layer").value}` : "";
  canvas.setAttribute("aria-label", `${typeLabels[graph.kind]}${scope}. Le tableau répertorie les arêtes.`);
  container.append(canvas);
  const width = canvas.clientWidth;
  const height = 236;
  const context = canvasContext(canvas, width, height);
  const points = new Map(vertexIds.map((id, index) => {
    const angle = 2 * Math.PI * index / vertexIds.length - Math.PI / 2;
    const x = width / 2 + Math.max(24, width / 2 - 77) * Math.cos(angle);
    const y = height / 2 + 71 * Math.sin(angle);
    return [id, [x, y]];
  }));
  for (const edge of graph.edges) {
    if (!points.has(edge.source) || !points.has(edge.target) || edge.source === edge.target) continue;
    const [x0, y0] = points.get(edge.source);
    const [x1, y1] = points.get(edge.target);
    const theta = Math.atan2(y1 - y0, x1 - x0);
    const x = x1 - 7 * Math.cos(theta);
    const y = y1 - 7 * Math.sin(theta);
    context.strokeStyle = graph.signed && edge.weight < 0 ? "#4083a9" : "#668e80";
    context.lineWidth = 1.3;
    context.beginPath();
    context.moveTo(x0, y0);
    context.lineTo(x, y);
    if (graph.directed) {
      context.lineTo(x - 8 * Math.cos(theta - .48), y - 8 * Math.sin(theta - .48));
      context.moveTo(x, y);
      context.lineTo(x - 8 * Math.cos(theta + .48), y - 8 * Math.sin(theta + .48));
    }
    context.stroke();
  }
  context.font = "12px system-ui";
  context.textAlign = "center";
  for (const [id, [x, y]] of points) {
    const node = nodes.get(id);
    const label = node.unit_index == null ? node.module_path : `Canal ${node.unit_index}`;
    context.fillStyle = id === byId("channel").value ? "#bf6728" : "#11675f";
    context.beginPath();
    context.arc(x, y, 6, 0, 2 * Math.PI);
    context.fill();
    context.fillStyle = "#162f30";
    context.fillText(label, x, y > height / 2 ? y + 20 : y - 15, Math.max(75, width / 3));
  }
  if (grouped) container.append(element("p", `Dessin de la couche ${byId("layer").value}. Le tableau contient les arêtes de toutes les couches.`, "meta"));
}

function showTopology() {
  const panel = byId("topology-panel");
  const area = byId("topology");
  const record = data.topology;
  area.replaceChildren();
  panel.hidden = !record;
  if (!record) return;

  byId("topology-context").textContent = [record.filtration, record.distance, record.backend, proofLabels[record.provenance]].filter(Boolean).join(" · ");
  if (record.status !== "computed") {
    area.append(element("p", record.reason ?? "Persistance indisponible.", "empty"));
    return;
  }
  const labels = Object.keys(record.diagrams);
  const layer = element("select");
  layer.setAttribute("aria-label", "Couche du code-barres");
  const barcodes = element("div", "", "barcode");
  setOptions(layer, labels.map((key) => ({key, label: key})), "Aucune couche");
  function bars() {
    barcodes.replaceChildren();
    const diagrams = record.diagrams[layer.value];
    if (!diagrams) return;
    barcodes.append(element("p", `${record.sample_ids.length} observations · coefficients modulo ${record.coefficient} · ${record.representation}`, "meta"));
    for (const [dimension, diagram] of diagrams.entries()) {
      const intervals = diagram.slice(0, rowLimit);
      const maximum = Math.max(1e-9, ...diagram.flatMap(([birth, death]) => death === null ? [birth] : [birth, death]));
      const scale = maximum * 1.06;
      barcodes.append(element("h3", `H${dimension} · ${diagram.length} intervalle(s)`));
      if (!intervals.length) continue;
      const canvas = element("canvas");
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", `Code-barres H${dimension}, ${intervals.length} intervalles`);
      const width = Math.max(180, barcodes.clientWidth);
      const height = intervals.length * 6 + 22;
      const context = canvasContext(canvas, width, height);
      const left = 12;
      intervals.forEach(([birth, death], index) => {
        context.strokeStyle = death === null ? "#a45517" : "#11675f";
        context.lineWidth = 2;
        context.setLineDash(death === null ? [4, 3] : []);
        context.beginPath();
        context.moveTo(left + birth / scale * (width - 24), 6 * index + 3);
        context.lineTo(left + (death ?? scale) / scale * (width - 24), 6 * index + 3);
        context.stroke();
      });
      context.setLineDash([]);
      context.font = "10px system-ui";
      context.fillStyle = "#4c6160";
      context.fillText("0", left, height - 3);
      context.textAlign = "right";
      context.fillText(valueText(scale), width - 12, height - 3);
      barcodes.append(canvas);
      barcodes.append(element("p", `${diagram.filter((pair) => pair[1] === null).length} intervalle(s) essentiel(s), en pointillé.`, "meta"));
    }
  }
  layer.addEventListener("change", bars);
  area.append(layer, barcodes, proofLinks(record.evidence_ids ?? []));
  bars();
}

function render() {
  const requestedModel = byId("model").value;
  const layerNodes = data.nodes.filter((node) => modelKey(node) === requestedModel);
  const units = layerNodes.filter((node) => unitKinds.has(node.kind));
  const modules = [...new Set((units.length ? units : layerNodes).map((node) => node.module_path))];
  setOptions(byId("layer"), modules.map((key) => ({key, label: key})), "Aucune couche");
  const selectedLayer = byId("layer").value;
  const layerUnits = units.filter((node) => node.module_path === selectedLayer);
  const groups = [...new Set(layerUnits.map((node) => node.group_id).filter(Boolean))];
  setOptions(byId("group"), groups.length ? [{key: "", label: "Tous les groupes"},
    ...groups.map((key) => ({key, label: key}))] : [], "Aucun groupe défini");
  const group = byId("group").value;
  const visible = layerUnits.filter((node) => !group || node.group_id === group);
  setOptions(byId("channel"), visible.map((node) => ({key: node.id, label: unitLabel(node)})), "Aucun canal");
  const selected = byId("channel").value;
  const plotRows = visible.map((node) => ({node, ...measures(node)}));
  byId("scatter").hidden = false;
  drawScatter(plotRows, selected);
  const columns = ["Canal", "Activité", "Centralité", "Effet mesuré"];
  const rows = plotRows.slice(0, rowLimit).map((row) => {
    const button = element("button", unitLabel(row.node), "channel");
    button.type = "button";
    button.addEventListener("click", () => {
      byId("channel").value = row.node.id;
      render();
      byId("channel").focus();
    });
    return [button, ...["activity", "centrality", "intervention"].map((category) => {
      const metric = row[category];
      const text = element("span", valueText(metric?.value));
      if (metric) text.title = `${metric.definition} · ${populationText(metric.population_id)}`;
      return text;
    })];
  });
  byId("channels").replaceChildren();
  if (rows.length) {
    const table = paperTable(columns, rows);
    [...table.tBodies[0].rows].forEach((row, index) => {
      if (plotRows[index].node.id === selected) row.classList.add("selected");
    });
    byId("channels").append(table);
  }
  if (plotRows.length > rowLimit) byId("channels").append(element("p", `${rowLimit} sur ${plotRows.length} canaux dans le tableau. Le sélecteur reste complet.`, "meta"));
  showChannel(nodes.get(selected), visible);
  const graphs = data.graphs.filter((graph) => graph.population_id === byId("population").value &&
    (!(graph.node_ids?.length || graph.edges?.length) || [
      ...(graph.node_ids ?? []), ...(graph.edges ?? []).map((edge) => edge.source),
    ].some((id) => modelKey(nodes.get(id)) === requestedModel)));
  setOptions(byId("graph"), graphs.map((g) => ({key: g.graph_id, label: typeLabels[g.kind] ?? g.kind})), "Aucun graphe");
  showGraph(graphs.find((g) => g.graph_id === byId("graph").value));
}

byId("summary").textContent = data.summary ?? "";
byId("provenance").textContent = proofLabels[data.provenance] ?? data.provenance;
byId("scope").textContent = data.capture_limit ?? `Export ${data.schema_version}`;
byId("manifest").href = data.export_href;
setOptions(byId("model"), models, "Aucun modèle");
const populationIds = [...new Set([...populations.keys(), ...data.metrics.map((m) => m.population_id), ...data.graphs.map((g) => g.population_id)])];
setOptions(byId("population"), populationIds.map((key) => ({key, label: populationText(key)})), "Aucune population");
for (const id of elements) byId(id).addEventListener("change", render);
byId("scatter").addEventListener("click", (event) => {
  const rect = event.currentTarget.getBoundingClientRect();
  const point = scatterPoints.find(({x, y}) => Math.hypot(event.clientX - rect.left - x, event.clientY - rect.top - y) < 13);
  if (point) {
    byId("channel").value = point.row.node.id;
    render();
  }
});
window.addEventListener("resize", render);
render();
showTopology();
