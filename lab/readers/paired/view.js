"use strict";

const tabs = [...document.querySelectorAll(".view-nav a")];
const views = [...document.querySelectorAll("[data-view]")];
const barcode = document.querySelector("[data-barcode]");
const intervals = barcode ? JSON.parse(barcode.dataset.barcode) : null;
const number = new Intl.NumberFormat("fr", {maximumSignificantDigits: 4});

function drawBarcode() {
  if (!barcode || barcode.closest("[data-view]").hidden) return;
  const site = barcode.querySelector("[data-barcode-site]").value;
  const region = barcode.querySelector("[data-barcode-region]").value;
  const direction = Number(barcode.querySelector("[data-barcode-direction]").value);
  const status = barcode.querySelector("[data-barcode-status]");
  const canvas = barcode.querySelector("[data-barcode-canvas]");
  const dataset = intervals[site]?.[region];
  const result = dataset?.directions[direction];
  canvas.hidden = !result?.bars.length;
  if (!result) {
    status.textContent = "Calcul absent pour cette sélection.";
    return;
  }
  const score = result.score === null ? "indisponible" : number.format(result.score);
  status.textContent = `${dataset.n} paires · ${result.bars.length} intervalle(s) H1 · somme des durées ${score} · ${dataset.backend}`;
  if (canvas.hidden) return;

  const endpoints = Object.values(intervals[site]).flatMap((payload) => payload.directions.flatMap((entry) =>
    entry.bars.flatMap(([birth, death]) => death === null ? [birth] : [birth, death])));
  const limit = Math.max(1, ...endpoints) * 1.06;
  const width = canvas.clientWidth;
  const height = Math.max(87, 9 * result.bars.length + 30);
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  context.font = "11px system-ui";
  context.textAlign = "center";
  const start = 23;
  const extent = width - start * 2;
  for (let tick = 0; tick <= 4; tick += 1) {
    const x = start + tick * extent / 4;
    context.strokeStyle = "#ced8cf";
    context.beginPath();
    context.moveTo(x, 5);
    context.lineTo(x, height - 21);
    context.stroke();
    context.fillStyle = "#4a5b58";
    context.fillText(number.format(tick * limit / 4), x, height - 5);
  }
  for (const [index, [birth, death]] of result.bars.entries()) {
    const y = 9 + index * 9;
    context.strokeStyle = death === null ? "#b56a0b" : "#14695e";
    context.lineWidth = 2;
    context.setLineDash(death === null ? [4, 3] : []);
    context.beginPath();
    context.moveTo(start + birth / limit * extent, y);
    context.lineTo(start + (death ?? limit) / limit * extent, y);
    context.stroke();
  }
}

function showView() {
  const selected = views.some((view) => "#" + view.id === location.hash) ? location.hash.slice(1) : views[0].id;
  for (const view of views) view.hidden = view.id !== selected;
  for (const tab of tabs) {
    if (tab.hash === "#" + selected) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  drawBarcode();
}

for (const area of document.querySelectorAll("[data-filterable]")) {
  const filters = [...area.querySelectorAll("select[data-match]")];
  const rows = [...area.querySelectorAll("tr[data-filter-row]")];
  const status = area.querySelector("[data-filter-count]");
  if (!status || !filters.length) continue;
  function update() {
    let shown = 0;
    for (const row of rows) {
      const visible = filters.every((filter) => !filter.value || row.dataset[filter.dataset.match] === filter.value);
      row.hidden = !visible;
      if (visible) shown += 1;
    }
    status.textContent = `${shown} ligne${shown > 1 ? "s" : ""} sur ${rows.length}`;
  }
  for (const filter of filters) filter.addEventListener("change", update);
  update();
}
window.addEventListener("hashchange", showView);
window.addEventListener("resize", drawBarcode);
if (barcode) barcode.addEventListener("change", drawBarcode);
showView();
