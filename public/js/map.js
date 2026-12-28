// Leaflet map helpers. Maps are tracked so route changes can clean them up.

const activeMaps = new Set();

export function destroyMaps() {
  for (const map of activeMaps) {
    try { map.remove(); } catch { /* already gone */ }
  }
  activeMaps.clear();
}

export function createMap(el, { center = [22.5, 79.5], zoom = 5, points = [], colorFn, radiusFn, tooltipFn, popupFn, onClick } = {}) {
  if (!el) return null;
  if (!window.L) throw new Error("Map library is not loaded.");
  const map = window.L.map(el, { scrollWheelZoom: false, worldCopyJump: true, attributionControl: true });
  map.setView(center, zoom);
  window.L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 18, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a> contributors',
  }).addTo(map);
  activeMaps.add(map);
  const layer = window.L.layerGroup().addTo(map);
  const addPoints = (items, options = {}) => {
    layer.clearLayers();
    const color = options.colorFn || colorFn || (() => "#0f766e");
    const radius = options.radiusFn || radiusFn || (() => 7);
    const tip = options.tooltipFn || tooltipFn || (() => "");
    const pop = options.popupFn || popupFn || null;
    const click = options.onClick || onClick || null;
    for (const p of items) {
      if (p.lat === null || p.lon === null || p.lat === undefined || p.lon === undefined) continue;
      const marker = window.L.circleMarker([p.lat, p.lon], {
        radius: radius(p), fillColor: color(p), color: "rgba(15,23,42,0.55)", weight: 1, fillOpacity: 0.88,
      });
      const text = tip(p);
      if (text) marker.bindTooltip(text, { direction: "top", sticky: true });
      if (pop) marker.bindPopup(pop(p));
      if (click) marker.on("click", () => click(p));
      marker.addTo(layer);
    }
  };
  addPoints(points);
  return { map, layer, addPoints, remove: () => { try { map.remove(); } catch { /* ignore */ } activeMaps.delete(map); } };
}

export function addAqiLegend(container) {
  if (!container) return;
  container.innerHTML = `<div class="legend-bar"><span><i style="background:#2E8B57"></i>Good 0–50</span><span><i style="background:#9ACD32"></i>Satisfactory 51–100</span><span><i style="background:#FFD700"></i>Moderate 101–200</span><span><i style="background:#FF8C00"></i>Poor 201–300</span><span><i style="background:#DC143C"></i>Very Poor 301–400</span><span><i style="background:#8B0000"></i>Severe 401–500</span></div>`;
}
