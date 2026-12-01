/* RESQ-AI Emergency Operations Centre Frontend Controller */

let currentResults = [];
let overviewMap = null;
let detailMap = null;
let overviewLayerGroup = null;
let detailLayerGroup = null;
let priorityChart = null;
let detectionChart = null;

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function setLoading(active, text = "Running 5-Agent Assessment Pipeline...") {
  const bar = document.getElementById("loadingBar");
  document.getElementById("loadingText").textContent = text;
  bar.classList.toggle("hidden", !active);
}

function switchView(viewId) {
  const buttons = document.querySelectorAll(".nav-item");
  const views = document.querySelectorAll(".view");
  const titleEl = document.getElementById("viewTitle");

  buttons.forEach((b) => {
    const isSelected = b.dataset.view === viewId;
    b.classList.toggle("active", isSelected);
    b.setAttribute("aria-selected", String(isSelected));
  });
  views.forEach((v) => v.classList.toggle("active", v.id === `view-${viewId}`));

  const activeBtn = document.querySelector(`.nav-item[data-view="${viewId}"]`);
  if (activeBtn) titleEl.textContent = activeBtn.textContent.trim();

  if (viewId === "overview" && overviewMap) {
    setTimeout(() => overviewMap.invalidateSize(), 120);
  }
  if (viewId === "map" && detailMap) {
    setTimeout(() => detailMap.invalidateSize(), 120);
  }
}

function initNavigation() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
}

function createTacticalMap(containerId) {
  const map = L.map(containerId).setView([12.98, 80.20], 11);

  const osmDark = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
    className: "osm-dark-tiles",
  }).addTo(map);

  const esriSat = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    {
      maxZoom: 19,
      attribution: "Esri World Imagery",
    }
  );

  L.control.layers({ "OSM Dark Tactical": osmDark, "Satellite (Esri)": esriSat }).addTo(map);
  const group = L.layerGroup().addTo(map);
  return { map, group };
}

function renderMapMarkers(map, layerGroup, results) {
  layerGroup.clearLayers();
  const geolocated = results.filter((r) => r.geospatial.has_coordinates);
  const bounds = [];

  geolocated.forEach((r) => {
    const { latitude: lat, longitude: lon } = r.geospatial;
    const prio = r.risk.priority;
    const color = prio === "High" ? "#ef4444" : prio === "Medium" ? "#f59e0b" : "#10b981";

    L.circleMarker([lat, lon], {
      radius: prio === "High" ? 11 : 8,
      color,
      fillColor: color,
      fillOpacity: 0.78,
      weight: 2,
    })
      .bindPopup(
        `<strong>${r.location_label}</strong><br/>
         Priority: <b>${prio}</b> (${r.risk.priority_score}/100)<br/>
         Damage: ${r.damage.damage_level}<br/>
         Flood: ${r.interpretation.water_coverage_pct}%<br/>
         Access: ${r.geospatial.accessibility}`
      )
      .addTo(layerGroup);
    bounds.push([lat, lon]);

    if (r.geospatial.route_coords && r.geospatial.route_coords.length >= 2) {
      L.polyline(r.geospatial.route_coords, {
        color: "#38bdf8",
        weight: 3.5,
        opacity: 0.85,
      })
        .bindTooltip(`Route: ${r.geospatial.route_distance_km} km (${r.geospatial.route_source})`)
        .addTo(layerGroup);
    }

    r.geospatial.nearest_facilities.forEach((f) => {
      L.circleMarker([f.latitude, f.longitude], {
        radius: 5,
        color: "#38bdf8",
        fillColor: "#0284c7",
        fillOpacity: 0.9,
      })
        .bindTooltip(`${f.name} (${f.facility_type}, ${f.distance_km} km)`)
        .addTo(layerGroup);
    });
  });

  if (bounds.length > 0) {
    map.fitBounds(bounds, { padding: [30, 30], maxZoom: 13 });
  }
}

function renderCharts(results) {
  const prioCounts = { High: 0, Medium: 0, Low: 0 };
  const detCounts = { person: 0, vehicle: 0, building: 0, flooded_area: 0 };

  results.forEach((r) => {
    prioCounts[r.risk.priority] = (prioCounts[r.risk.priority] || 0) + 1;
    Object.keys(detCounts).forEach((k) => {
      detCounts[k] += r.interpretation.class_counts[k] || 0;
    });
  });

  if (priorityChart) priorityChart.destroy();
  priorityChart = new Chart(document.getElementById("priorityChart"), {
    type: "bar",
    data: {
      labels: ["High", "Medium", "Low"],
      datasets: [
        {
          label: "Zones",
          data: [prioCounts.High, prioCounts.Medium, prioCounts.Low],
          backgroundColor: ["#ef4444", "#f59e0b", "#10b981"],
        },
      ],
    },
    options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } },
  });

  if (detectionChart) detectionChart.destroy();
  detectionChart = new Chart(document.getElementById("detectionChart"), {
    type: "bar",
    data: {
      labels: ["People", "Vehicles", "Buildings", "Flooded Zones"],
      datasets: [
        {
          label: "Detections",
          data: [detCounts.person, detCounts.vehicle, detCounts.building, detCounts.flooded_area],
          backgroundColor: ["#38bdf8", "#10b981", "#facc15", "#ef4444"],
        },
      ],
    },
    options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } },
  });
}

function updateDashboard(results) {
  currentResults = results;
  const highCount = results.filter((r) => r.risk.priority === "High").length;
  const geoCount = results.filter((r) => r.geospatial.has_coordinates).length;
  const peopleCount = results.reduce((acc, r) => acc + (r.interpretation.class_counts.person || 0), 0);
  const avgWater =
    results.length > 0
      ? (results.reduce((acc, r) => acc + r.interpretation.water_coverage_pct, 0) / results.length).toFixed(1)
      : "0";

  document.getElementById("kpiZones").textContent = results.length;
  document.getElementById("kpiGeo").textContent = `${geoCount} geolocated`;
  document.getElementById("kpiHigh").textContent = highCount;
  document.getElementById("kpiPeople").textContent = peopleCount;
  document.getElementById("kpiWater").textContent = `${avgWater}%`;

  renderMapMarkers(overviewMap, overviewLayerGroup, results);
  renderMapMarkers(detailMap, detailLayerGroup, results);
  renderCharts(results);
  renderAnalysisSelector(results);
  renderGeoCards(results);
  renderResponseCards(results);
}

function renderAnalysisSelector(results) {
  const select = document.getElementById("zoneSelect");
  select.innerHTML = "";
  const empty = document.getElementById("analysisEmpty");
  const content = document.getElementById("analysisContent");

  if (!results.length) {
    empty.classList.remove("hidden");
    content.classList.add("hidden");
    return;
  }

  empty.classList.add("hidden");
  content.classList.remove("hidden");

  results.forEach((r, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = `${r.item_id} — ${r.location_label} (${r.risk.priority})`;
    select.appendChild(opt);
  });

  select.onchange = () => renderSelectedAnalysis(results[Number(select.value)]);
  renderSelectedAnalysis(results[0]);
}

function renderSelectedAnalysis(res) {
  const img = document.getElementById("annotatedImg");
  const noImg = document.getElementById("noImgNotice");
  if (res.interpretation.annotated_image_b64) {
    img.src = `data:image/png;base64,${res.interpretation.annotated_image_b64}`;
    img.classList.remove("hidden");
    noImg.classList.add("hidden");
  } else {
    img.classList.add("hidden");
    noImg.classList.remove("hidden");
  }

  document.getElementById("interpSummary").textContent = res.interpretation.summary;
  document.getElementById("damageSummary").textContent = res.damage.explanation;
  document.getElementById("damageLimits").textContent = `Confidence Limits: ${res.damage.confidence_limitations}`;
  document.getElementById("riskRationale").textContent = res.risk.rationale;

  const ul = document.getElementById("damageIndicators");
  ul.innerHTML = "";
  res.damage.indicators.forEach((ind) => {
    const li = document.createElement("li");
    li.textContent = ind;
    ul.appendChild(li);
  });

  const tbody = document.querySelector("#traceTable tbody");
  tbody.innerHTML = "";
  res.traces.forEach((t) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(t.agent_name)}</td><td>${escapeHtml(t.status.toUpperCase())}</td><td>${escapeHtml(t.duration_ms)}</td><td>${escapeHtml(t.message)}</td>`;
    tbody.appendChild(tr);
  });
}

function renderGeoCards(results) {
  const container = document.getElementById("geoZoneCards");
  container.innerHTML = "";
  results.forEach((r) => {
    const card = document.createElement("div");
    card.className = "agent-card";
    const coords = r.geospatial.has_coordinates
      ? `${r.geospatial.latitude.toFixed(5)}, ${r.geospatial.longitude.toFixed(5)}`
      : "Unavailable (not invented)";
    const routeTxt =
      r.geospatial.route_distance_km !== null
        ? `${r.geospatial.route_distance_km} km (${r.geospatial.route_source})`
        : "N/A";
    card.innerHTML = `
      <div class="agent-title">${escapeHtml(r.location_label)} • ${escapeHtml(r.geospatial.accessibility)}</div>
      <p><strong>Coordinates:</strong> ${escapeHtml(coords)}</p>
      <p><strong>Weather:</strong> ${escapeHtml(r.geospatial.weather_summary)}</p>
      <p><strong>Nearest Route:</strong> ${escapeHtml(routeTxt)}</p>
      <p class="muted">${escapeHtml(r.geospatial.road_status_notes)}</p>
    `;
    container.appendChild(card);
  });
}

function renderResponseCards(results) {
  const container = document.getElementById("responseCards");
  container.innerHTML = "";
  results.forEach((r) => {
    const card = document.createElement("div");
    card.className = "panel";
    card.innerHTML = `
      <div class="panel-header">
        <h2>[${escapeHtml(r.risk.priority)} Priority] ${escapeHtml(r.location_label)}</h2>
      </div>
      <p><strong>Teams:</strong> ${escapeHtml(r.response.recommended_teams.join(", "))}</p>
      <p><strong>Equipment:</strong> ${escapeHtml(r.response.recommended_equipment.join(", "))}</p>
      <p><strong>Supplies:</strong> ${escapeHtml(r.response.recommended_supplies.join(", "))}</p>
      <p><strong>Route Guidance:</strong> ${escapeHtml(r.response.route_guidance)}</p>
    `;
    container.appendChild(card);
  });
}

async function fetchStatusAndFeeds() {
  const statusRes = await fetch("/api/status");
  const status = await statusRes.json();
  document.getElementById("cvBadge").textContent = `CV: ${status.cv_backend.toUpperCase()}`;
  document.getElementById("facBadge").textContent = `OSM: ${status.facilities_count} Facilities`;
  document.getElementById("sidebarStatus").innerHTML = `<div class="status-dot"></div><span>EOC API Online • ${status.cv_backend}</span>`;

  const apiGrid = document.getElementById("apiMatrix");
  apiGrid.innerHTML = "";
  Object.entries(status.apis).forEach(([name, enabled]) => {
    const div = document.createElement("div");
    div.className = "agent-card";
    div.innerHTML = `
      <div class="agent-title">${name}</div>
      <p>${enabled ? "Active / Configured" : "Not Configured (Safe Fallback)"}</p>
    `;
    apiGrid.appendChild(div);
  });

  const wRes = await fetch("/api/weather?lat=13.0827&lon=80.2707");
  const w = await wRes.json();
  document.getElementById("weatherChip").textContent =
    `Chennai: ${w.temperature_c}°C • ${w.rainfall_alert} • 24h Rain: ${w.next_24h_precip_mm} mm (${w.source})`;

  const gRes = await fetch("/api/alerts");
  const g = await gRes.json();
  document.getElementById("gdacsSource").textContent = g.source;
  const gList = document.getElementById("gdacsAlerts");
  gList.innerHTML = "";
  if (!g.alerts.length) {
    gList.innerHTML = `<div class="alert-item">No active India flood alerts returned or feed offline.</div>`;
  } else {
    g.alerts.forEach((a) => {
      const item = document.createElement("div");
      item.className = "alert-item";
      item.innerHTML = `<strong>[${a.alert_level}] ${a.name}</strong> — ${a.severity || "Flood event"} (${a.from_date})`;
      gList.appendChild(item);
    });
  }
}

async function runPreset(endpoint, label, targetView = "overview") {
  setLoading(true, label);
  try {
    const dt = document.getElementById("disasterSelect").value;
    const res = await fetch(`${endpoint}?disaster_type=${encodeURIComponent(dt)}`, { method: "POST" });
    const data = await res.json();
    updateDashboard(data.results || []);
    switchView(targetView);
  } finally {
    setLoading(false);
  }
}

async function runUpload() {
  const input = document.getElementById("fileInput");
  if (!input.files.length) {
    alert("Please select at least one image, video, or CSV file.");
    return;
  }
  const form = new FormData();
  for (const f of input.files) form.append("files", f);
  form.append("location_label", document.getElementById("inputLocation").value);
  form.append("latitude", document.getElementById("inputLat").value);
  form.append("longitude", document.getElementById("inputLon").value);
  form.append("disaster_type", document.getElementById("disasterSelect").value);

  setLoading(true, "Uploading and executing 5-Agent Assessment Pipeline...");
  try {
    const res = await fetch("/api/assess/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      alert("Upload error: " + JSON.stringify(data.detail));
      return;
    }
    updateDashboard(data.results || []);
    switchView("analysis");
  } finally {
    setLoading(false);
  }
}

async function evaluateGnss() {
  const form = new FormData();
  const f = document.getElementById("gnssFile").files[0];
  if (f) form.append("file", f);
  form.append("use_sample", "true");
  form.append("gt_lat", document.getElementById("gtLat").value);
  form.append("gt_lon", document.getElementById("gtLon").value);

  const res = await fetch("/api/gnss/evaluate", { method: "POST", body: form });
  const data = await res.json();
  const acc = data.accuracy || {};
  document.getElementById("gnssAccuracyResult").textContent =
    acc.evaluated_count > 0
      ? `First Fix Error vs Ground Truth: ${acc.mean_error_m} m (Target <= 10.0 m: ${acc.meets_10m_target ? "PASS" : "EXCEEDS TARGET"})`
      : acc.note || "No GNSS fixes parsed.";

  const tbody = document.querySelector("#gnssTable tbody");
  tbody.innerHTML = "";
  (data.points || []).forEach((p) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${p.latitude}</td><td>${p.longitude}</td><td>${p.altitude_m ?? "-"}</td><td>${p.timestamp}</td><td>${p.constellation}</td><td>${p.hdop ?? "-"}</td><td>${p.is_hardware_verified}</td>`;
    tbody.appendChild(tr);
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  initNavigation();
  const ov = createTacticalMap("overviewMap");
  overviewMap = ov.map;
  overviewLayerGroup = ov.group;

  const dt = createTacticalMap("detailMap");
  detailMap = dt.map;
  detailLayerGroup = dt.group;

  document.getElementById("btnLoadFloodnet").onclick = () =>
    runPreset("/api/assess/floodnet", "Running YOLOv8n + Open-Meteo + Chennai OSM on FloodNet...");
  document.getElementById("btnLoadDemo").onclick = () =>
    runPreset("/api/assess/demo", "Running 5-Agent Pipeline on Synthetic Demo...");
  document.getElementById("btnRunSampleVideo").onclick = () =>
    runPreset("/api/assess/video", "Sampling UAV Video Keyframes & Running YOLOv8n...", "analysis");
  document.getElementById("btnRunUpload").onclick = runUpload;
  document.getElementById("btnEvalGnss").onclick = evaluateGnss;
  document.getElementById("btnSaveKeys").onclick = async () => {
    const form = new FormData();
    form.append("gemini_api_key", document.getElementById("geminiKeyInput").value);
    form.append("google_maps_api_key", document.getElementById("mapsKeyInput").value);
    const res = await fetch("/api/config/keys", { method: "POST", body: form });
    const data = await res.json();
    document.getElementById("keySaveMsg").textContent =
      `Updated session keys — Gemini Live: ${data.gemini_configured}, Google Maps: ${data.google_maps_configured}`;
    await fetchStatusAndFeeds();
  };

  document.getElementById("btnGeocode").onclick = async () => {
    const q = document.getElementById("inputLocation").value;
    const res = await fetch(`/api/geocode?q=${encodeURIComponent(q)}`);
    const data = await res.json();
    if (data.latitude !== null && data.longitude !== null) {
      document.getElementById("inputLat").value = data.latitude;
      document.getElementById("inputLon").value = data.longitude;
    } else {
      alert("No geocoding match found.");
    }
  };

  document.getElementById("fileInput").onchange = (e) => {
    const strip = document.getElementById("filePreviewList");
    strip.innerHTML = "";
    for (const file of e.target.files) {
      const box = document.createElement("div");
      box.className = "preview-thumb";
      if (file.type.startsWith("image/")) {
        const img = document.createElement("img");
        img.src = URL.createObjectURL(file);
        box.appendChild(img);
      }
      const lbl = document.createElement("span");
      lbl.textContent = file.name;
      box.appendChild(lbl);
      strip.appendChild(box);
    }
  };

  await fetchStatusAndFeeds();
  await evaluateGnss();
  // Auto-populate dashboard immediately on first load
  await runPreset("/api/assess/floodnet", "Loading FloodNet + Chennai EOC Situation...", "overview");
});
