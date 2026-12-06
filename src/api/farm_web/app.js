"use strict";

const el = id => document.getElementById(id);
let token = "";
let fields = [];
let records = new Map();
let nextOffset = null;
let draft = null;
let points = [];
let drawing = false;
let outline;
let draftLayer;
let overlay;
let objectUrl;
let viewRequest = 0;
let fieldRequest = 0;
let chartPoints = [];
let chatContext = null;
let chatLayer = null;
let pendingJob = false;
let failedJobId = null;

const map = window.L && L.map("map", {maxZoom: 20}).setView([15, 0], 2);
const base = map && L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxNativeZoom: 19, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
});
if (!map) el("map").textContent = "Map library unavailable. You can still upload a GeoJSON boundary.";
el("basemap").addEventListener("change", event => {
  if (map) event.target.checked ? base.addTo(map) : base.remove();
});

function notice(message) {
  el("status").textContent = message;
}
async function api(path, {method = "GET", data, image = false} = {}) {
  const headers = token ? {Authorization: `Bearer ${token}`} : {};
  if (data !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {method, headers, body: data === undefined ? undefined : JSON.stringify(data)});
  if (!response.ok) {
    if (response.status === 401) el("auth").open = true;
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  if (response.status === 204) return null;
  return image ? response.blob() : response.json();
}
function action(work) {
  return async event => {
    event?.preventDefault();
    try { await work(event); } catch (error) { notice(error.message); }
  };
}
function options(element, values, placeholder, selected) {
  element.replaceChildren(new Option(placeholder, ""));
  values.forEach(({id, name}) => element.add(new Option(name, id)));
  if (values.some(item => item.id === selected)) element.value = selected;
}
const selectedField = () => fields.find(field => field.id === el("field").value);

async function previewDraft() {
  const box = el("boundary-preview");
  if (!draft) {
    box.hidden = true;
    box.replaceChildren();
    return;
  }
  const assessment = await api("/fields/preview", {method: "POST", data: {geometry: draft}});
  box.hidden = false;
  box.replaceChildren();
  const summary = document.createElement("p");
  summary.textContent = `Preview: ${assessment.area_ha} ha (${assessment.crs}) · `
    + `${assessment.eligible_pixels.ndvi} NDVI (10m) px · ${assessment.eligible_pixels.ndmi} NDMI (20m) px`;
  box.append(summary);
  assessment.warnings.forEach(text => {
    const warn = document.createElement("p");
    warn.className = "warn";
    warn.textContent = text;
    box.append(warn);
  });
}

async function farms(preferred) {
  const list = await api("/farms");
  options(el("farm"), list, "Select farm", preferred || el("farm").value || list[0]?.id);
  await loadFields();
}
async function loadFields(preferred) {
  const farm = el("farm").value;
  el("delete-farm").disabled = !farm;
  const result = farm ? await api(`/farms/${farm}/fields`) : [];
  if (farm !== el("farm").value) return;
  fields = result;
  options(el("field"), fields, "Select field", preferred || el("field").value || fields[0]?.id);
  await loadField(true);
  await alerts(farm);
  await loadTelemetry(farm);
}

async function loadTelemetry(farm) {
  const target = el("telemetry");
  if (!farm) {
    target.textContent = "Select a farm to view processing telemetry.";
    return;
  }
  const t = await api(`/farms/${farm}/telemetry`);
  const mb = (t.stored_raster_bytes / (1024 * 1024)).toFixed(2);
  const delay = t.avg_discovery_delay_seconds === null ? "n/a" : `${t.avg_discovery_delay_seconds}s`;
  target.textContent = `Jobs: ${t.completed_jobs} ok / ${t.failed_jobs} failed · `
    + `Observations: ${t.stored_observations} (${mb} MiB) · Avg delay: ${delay}`;
}
function clearOverlay() {
  overlay?.remove();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
}
function showBoundary(field, fit) {
  outline?.remove();
  if (!map || !field) return;
  outline = L.geoJSON(field.geometry, {interactive: false, style: {color: "#163e32", fill: false}}).addTo(map);
  if (fit) map.fitBounds(outline.getBounds().pad(.25), {maxZoom: 18});
}

async function loadEvents(field) {
  const container = el("events");
  container.replaceChildren();
  if (!field) return;
  const list = await api(`/fields/${field.id}/events`);
  if (!list.length) {
    container.textContent = "No activities logged for this boundary version.";
    return;
  }
  list.slice(0, 10).forEach(item => {
    const row = document.createElement("p");
    row.textContent = `${item.event_date} · ${item.event_type}${item.notes ? ` — ${item.notes}` : ""}`;
    container.append(row);
  });
}

async function loadField(reset = false, offset = 0) {
  const request = ++fieldRequest;
  const field = selectedField();
  el("follow").disabled = !field;
  el("follow").textContent = field?.following ? "Pause following" : "Follow field";
  if (reset) {
    ++viewRequest;
    records.clear();
    clearOverlay();
    el("messages").replaceChildren();
    chatContext = null;
    chatLayer = null;
    showBoundary(field, true);
  }
  if (!field) {
    pendingJob = false;
    failedJobId = null;
    el("replay-job").hidden = true;
    el("more").hidden = true;
    el("imagery-status").textContent = "Select a field to view imagery.";
    el("events").replaceChildren();
    fillObservations(true);
    await showImage();
    return;
  }
  const result = await api(`/fields/${field.id}/observations?offset=${offset}`);
  if (request !== fieldRequest || field.id !== selectedField()?.id) return;
  if (!offset) records.clear();
  result.items.forEach(item => records.set(item.id, item));
  nextOffset = result.next_offset;
  el("more").hidden = nextOffset === null;
  const job = result.latest_job;
  pendingJob = ["queued", "running"].includes(job?.state);
  failedJobId = job?.state === "failed" ? job.id : null;
  el("replay-job").hidden = !failedJobId;
  const progress = job ? ` · Job ${job.state}${job.total === null ? "" : ` (${job.processed}/${job.total})`}` : "";
  el("imagery-status").textContent = [
    `${field.area} ha`,
    `Status: ${result.field_status}`,
    result.last_usable ? `Last usable ${result.last_usable.slice(0, 10)}${result.stale ? " (stale)" : ""}` : "No usable imagery yet",
    result.last_check ? `Catalog checked ${result.last_check.slice(0, 10)}` : "Catalog check pending",
  ].join(" · ") + progress;
  fillObservations(reset);
  await loadEvents(field);
  await showImage();
}
function observationOption(item) {
  return {id: item.id, name: item.acquired.slice(0, 19).replace("T", " ") + " UTC"};
}
function fillObservations(reset) {
  const items = [...records.values()].sort((a, b) => b.acquired.localeCompare(a.acquired));
  const dates = items.map(observationOption);
  const after = !reset && el("after").value || items.find(item => item.status === "usable")?.id || items[0]?.id;
  options(el("after"), dates, "Select observation", after);
  options(el("before"), dates, "Select earlier date", !reset ? el("before").value : "");
  plot(items);
}
function plot(items) {
  const metric = el("chart-metric").value || "ndvi";
  el("trend-title").textContent = `${metric.toUpperCase()} history`;
  const canvas = el("trend");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const points = items.filter(item => item.metrics?.[metric]?.usable).reverse();
  chartPoints = [];
  if (!points.length) return;
  const first = Date.parse(points[0].acquired);
  const span = Math.max(1, Date.parse(points.at(-1).acquired) - first);
  ctx.font = "14px system-ui";
  for (const index of [-1, 0, 1]) {
    const y = 80 - index * 59;
    ctx.fillStyle = "#42544a";
    ctx.fillText(index, 6, y + 4);
    ctx.fillStyle = "#dbe1da";
    ctx.fillRect(33, y, canvas.width - 51, 1);
  }
  ctx.strokeStyle = "#28624c";
  ctx.beginPath();
  chartPoints = points.map((item, index) => {
    const x = 35 + (Date.parse(item.acquired) - first) / span * (canvas.width - 60);
    const y = 80 - item.metrics[metric].median * 59;
    if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    return {x, y, id: item.id};
  });
  ctx.stroke();
  ctx.fillStyle = "#28624c";
  chartPoints.forEach(({x, y}) => {
    ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
  });
  ctx.fillText(points[0].acquired.slice(0, 10), 35, 159);
  if (points.length > 1) ctx.fillText(points.at(-1).acquired.slice(0, 10), canvas.width - 95, 159);
}

async function showImage() {
  const request = ++viewRequest;
  clearOverlay();
  const field = selectedField();
  const after = records.get(el("after").value);
  const before = records.get(el("before").value);
  const layer = el("layer").value;
  el("measurement").textContent = "";
  el("legend").textContent = layer === "rgb" ? "True color · Transparent areas lack usable pixels."
    : layer === "change" ? "NDVI change · Red −0.35 · Cream 0 · Green +0.35"
      : `${layer.toUpperCase()} · Red −1 · Cream 0 · Green +1`;
  if (!field || !after) return;
  const metric = layer === "ndmi" ? "ndmi" : "ndvi";
  const [west, south, east, north] = after.bounds[metric];
  let path = `/fields/${field.id}/observations/${after.id}/image?layer=${layer}`;
  const stats = after.metrics[metric];
  const maskLabel = stats.mask_version ? ` · Mask ${stats.mask_version}` : "";
  let summary = `${after.acquired.slice(0, 10)} · ${metric.toUpperCase()} (${stats.resolution_m}m) · `
    + `${Math.round(stats.coverage * 100)}% usable area${maskLabel}`;
  if (layer === "change") {
    if (!before || before.acquired >= after.acquired) {
      el("measurement").textContent = "Choose an earlier observation in Compare with.";
      return;
    }
    path = `/fields/${field.id}/comparison?before=${before.id}&after=${after.id}`;
    const result = await api(path);
    const change = result.ndvi_change;
    const patchNote = result.patches ? ` · ${result.patches.affected_area_ha.toFixed(2)} ha declined` : "";
    summary = `${before.acquired.slice(0, 10)} to ${after.acquired.slice(0, 10)} · ${Math.round(change.coverage * 100)}% common valid area · `
      + (change.usable ? `Median change ${change.median.toFixed(2)}${patchNote}` : "Insufficient common coverage");
    path += "&format=png";
  }
  const blob = await api(path, {image: true});
  if (request !== viewRequest) return;
  el("measurement").textContent = summary;
  if (map) {
    objectUrl = URL.createObjectURL(blob);
    overlay = L.imageOverlay(objectUrl, [[south, west], [north, east]], {opacity: .9}).addTo(map);
    outline?.bringToFront();
  }
}
function renderDraft() {
  draftLayer?.remove();
  if (!map) return;
  if (draft) draftLayer = L.geoJSON(draft, {style: {color: "#b96b22"}, interactive: false}).addTo(map);
  else if (points.length) draftLayer = L.polyline(points.map(([lng, lat]) => [lat, lng]), {color: "#b96b22"}).addTo(map);
}
function button(label, callback) {
  const item = document.createElement("button");
  item.type = "button";
  item.textContent = label;
  item.addEventListener("click", action(callback));
  return item;
}
async function alerts(farm) {
  const evalSummary = el("alert-eval");
  if (!farm) {
    el("alerts").replaceChildren();
    evalSummary.textContent = "";
    return;
  }
  const [list, evaluation] = await Promise.all([
    api(`/farms/${farm}/alerts`),
    api(`/farms/${farm}/alerts/evaluation`),
  ]);
  if (farm !== el("farm").value) return;
  if (evaluation.reviewed_count) {
    const rate = Math.round((evaluation.useful_rate || 0) * 100);
    evalSummary.textContent = `Reviewed: ${evaluation.reviewed_count} · Useful: ${rate}% · Mode: ${evaluation.recommended_mode}`;
  } else {
    evalSummary.textContent = `Mode: ${evaluation.recommended_mode} (awaiting scouting feedback)`;
  }
  el("alerts").replaceChildren();
  if (!list.length) el("alerts").textContent = "No scouting alerts.";
  list.forEach(alert => {
    const name = fields.find(field => field.id === alert.field)?.name || "Field";
    const row = document.createElement("div");
    row.className = "message";
    const title = document.createElement("p");
    title.textContent = `${name} · NDVI decline · ${alert.created.slice(0, 10)}`;
    row.append(title);
    if (alert.metrics?.trigger_reason) {
      const reason = document.createElement("p");
      reason.className = "meta";
      reason.textContent = alert.metrics.trigger_reason;
      row.append(reason);
    }
    if (alert.metrics?.scouting_check) {
      const check = document.createElement("p");
      check.className = "meta";
      check.textContent = alert.metrics.scouting_check;
      row.append(check);
    }
    row.append(button("View change", async () => {
      el("field").value = alert.field;
      await loadField(true);
      el("before").value = alert.baseline;
      el("after").value = alert.observation;
      el("layer").value = "change";
      await showImage();
    }));
    for (const useful of [true, false]) {
      row.append(button(useful ? "Useful" : "Not useful", async () => {
        await api(`/farms/${farm}/alerts/${alert.id}/feedback`, {method: "POST", data: {useful}});
        notice("Scouting feedback saved.");
      }));
    }
    el("alerts").append(row);
  });
}

el("login").addEventListener("submit", action(async event => {
  const form = event.target;
  const result = await api("/auth/token", {method: "POST", data: Object.fromEntries(new FormData(form))});
  token = result.access_token; form.reset(); el("auth").open = false; notice(""); await farms();
}));
el("token").addEventListener("submit", action(async event => {
  token = new FormData(event.target).get("token").trim();
  event.target.reset(); el("auth").open = false; notice(""); await farms();
}));
el("farm").addEventListener("change", action(() => loadFields()));
el("field").addEventListener("change", action(() => loadField(true)));
el("chart-metric").addEventListener("change", () => plot([...records.values()].sort((a, b) => b.acquired.localeCompare(a.acquired))));
el("farm-create").addEventListener("submit", action(async event => {
  const result = await api("/farms", {method: "POST", data: Object.fromEntries(new FormData(event.target))});
  event.target.reset(); await farms(result.id);
}));
el("delete-farm").addEventListener("click", action(async () => {
  const farm = el("farm").value;
  if (!farm || !window.confirm("Delete this farm and all its boundaries, observations, and alerts?")) return;
  await api(`/farms/${farm}`, {method: "DELETE"});
  notice("Farm deleted.");
  await farms();
}));
el("locate").addEventListener("submit", action(event => {
  if (!map) throw new Error("The map is unavailable.");
  const form = new FormData(event.target);
  map.setView([Number(form.get("lat")), Number(form.get("lon"))], 16);
}));
el("draw").addEventListener("click", action(async () => {
  if (!map) throw new Error("The map is unavailable.");
  if (!drawing) {
    draft = null; points = []; drawing = true; renderDraft(); await previewDraft();
    el("draw").textContent = "Finish boundary";
    notice("Click each corner on the map, then finish the boundary.");
  } else {
    if (points.length < 3) throw new Error("Draw at least three corners.");
    draft = {type: "Polygon", coordinates: [[...points, points[0]]]};
    drawing = false; renderDraft(); el("draw").textContent = "Draw boundary";
    await previewDraft();
    notice("Boundary ready to save.");
  }
}));
map?.on("click", event => {
  if (!drawing) return;
  points.push([event.latlng.lng, event.latlng.lat]);
  renderDraft();
});
el("clear").addEventListener("click", () => {
  points = []; draft = null; drawing = false; renderDraft();
  el("boundary-preview").hidden = true; el("boundary-preview").replaceChildren();
  el("draw").textContent = "Draw boundary";
});
el("geojson").addEventListener("change", action(async event => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > 100000) throw new Error("GeoJSON exceeds the upload limit.");
  const json = JSON.parse(await file.text());
  const geometry = json.type === "Feature" ? json.geometry : json;
  if (!["Polygon", "MultiPolygon"].includes(geometry?.type)) throw new Error("Upload a Polygon or MultiPolygon.");
  el("clear").click(); draft = geometry; renderDraft();
  await previewDraft();
  if (draftLayer?.getBounds().isValid()) map.fitBounds(draftLayer.getBounds().pad(.25));
}));
el("field-create").addEventListener("submit", action(async event => {
  const farm = el("farm").value;
  if (!farm || !draft) throw new Error("Select a farm and finish a boundary first.");
  const result = await api(`/farms/${farm}/fields`, {method: "POST", data: {
    name: new FormData(event.target).get("name"), geometry: draft,
  }});
  event.target.reset(); el("clear").click(); await loadFields(result.id);
}));
el("replace-boundary").addEventListener("click", action(async () => {
  const field = selectedField();
  if (!field || !draft) throw new Error("Select a field and finish a boundary first.");
  await api(`/fields/${field.id}`, {method: "PATCH", data: {geometry: draft}});
  el("clear").click(); await loadFields(field.id);
}));
el("event-create").addEventListener("submit", action(async event => {
  const field = selectedField();
  if (!field) throw new Error("Select a field before logging activity.");
  const form = event.target;
  await api(`/fields/${field.id}/events`, {method: "POST", data: Object.fromEntries(new FormData(form))});
  form.reset();
  await loadEvents(field);
  notice("Field activity saved.");
}));
el("replay-job").addEventListener("click", action(async () => {
  if (!failedJobId) return;
  await api(`/jobs/${failedJobId}/replay`, {method: "POST"});
  notice("Failed job re-queued.");
  await loadField();
}));
el("follow").addEventListener("click", action(async () => {
  const field = selectedField();
  if (!field) return;
  await api(`/fields/${field.id}`, {method: "PATCH", data: {following: !field.following}});
  await loadFields(field.id);
}));
el("refresh").addEventListener("click", action(async () => {
  await loadField(); await alerts(el("farm").value);
}));
el("more").addEventListener("click", action(() => loadField(false, nextOffset)));
for (const id of ["before", "after", "layer"]) el(id).addEventListener("change", action(showImage));
el("trend").addEventListener("click", action(async event => {
  const canvas = el("trend");
  const bounds = canvas.getBoundingClientRect();
  if (!chartPoints.length) return;
  const x = (event.clientX - bounds.left) * canvas.width / bounds.width;
  const point = chartPoints.reduce((best, item) => Math.abs(item.x - x) < Math.abs(best.x - x) ? item : best);
  const metric = el("chart-metric").value || "ndvi";
  el("after").value = point.id; el("layer").value = metric; await showImage();
}));
async function streamChat(farmId, payload, onDelta) {
  const headers = {"Content-Type": "application/json"};
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetch(`/farms/${farmId}/chat/stream`, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    if (response.status === 401) el("auth").open = true;
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult = null;
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, {stream: true});
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";
    for (const frame of frames) {
      let eventType = "message";
      let dataText = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) eventType = line.slice(6).trim();
        else if (line.startsWith("data:")) dataText += line.slice(5).trim();
      }
      if (!dataText) continue;
      const parsed = JSON.parse(dataText);
      if (eventType === "delta" && parsed.text) onDelta(parsed.text);
      else if (eventType === "evidence") finalResult = parsed;
    }
  }
  return finalResult;
}

el("chat").addEventListener("submit", action(async event => {
  const field = selectedField();
  if (!field) throw new Error("Select a field before asking a question.");
  const form = event.target;
  const question = new FormData(form).get("question");
  const history = el("messages");
  const message = document.createElement("div");
  message.className = "message";
  const prompt = document.createElement("p");
  prompt.textContent = question; message.append(prompt);
  const answer = document.createElement("p");
  answer.textContent = "Checking field observations...";
  message.append(answer);
  history.append(message);
  let streamed = "";
  const payload = {
    field_id: field.id, question, start: el("start").value || null, end: el("end").value || null,
    previous: chatContext, previous_metric: chatLayer, include_weather: el("weather-context").checked,
  };
  const response = await streamChat(field.farm, payload, chunk => {
    streamed += chunk;
    answer.textContent = streamed;
    history.scrollTop = history.scrollHeight;
  });
  if (!response || selectedField()?.id !== field.id) return;
  chatContext = response.context || chatContext;
  chatLayer = response.layer || chatLayer;
  answer.textContent = [response.answer, response.viewing_note].filter(Boolean).join(" ");
  if (response.weather) {
    const source = document.createElement("a");
    source.href = response.weather.source_url;
    source.textContent = response.weather.source;
    source.target = "_blank";
    source.rel = "noopener noreferrer";
    message.append(source);
  }
  if (response.references?.length) {
    const references = document.createElement("details");
    const heading = document.createElement("summary");
    heading.textContent = "Agronomy references";
    references.append(heading);
    response.references.forEach(({source, excerpt}) => {
      const paragraph = document.createElement("p");
      paragraph.textContent = `${source} · ${excerpt}`;
      references.append(paragraph);
    });
    message.append(references);
  }
  response.evidence.forEach(item => {
    const card = document.createElement("div");
    card.className = "evidence-card";
    const metric = response.layer || "ndvi";
    const stats = item.metrics?.[metric];
    const detail = document.createElement("p");
    detail.textContent = `${item.acquired.slice(0, 10)} · ${item.source || "Sentinel-2 L2A"} · `
      + `${item.resolution_m || 10}m · ${Math.round((item.usable_coverage ?? stats?.coverage ?? 0) * 100)}% usable`;
    card.append(detail);
    card.append(button(`Open ${item.acquired.slice(0, 10)}`, async () => {
      if (selectedField()?.id !== field.id) return;
      records.set(item.id, item); fillObservations(false);
      el("after").value = item.id; el("layer").value = response.layer; await showImage();
    }));
    message.append(card);
  });
  form.reset(); history.scrollTop = history.scrollHeight;
}));

window.setInterval(() => {
  if (pendingJob && !document.hidden && selectedField()) {
    loadField().catch(error => {
      pendingJob = false;
      notice(error.message);
    });
  }
}, 20000);
farms().catch(error => notice(error.message));
