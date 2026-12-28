// Weather Intelligence - Weatheroni engine (live Open-Meteo weather + linked air quality).
import * as C from "../core.js";
import { createChart, lineDataset } from "../charts.js";
import { fetchLive, hourlySlice, hourlyStripHtml, dailySlice, dailyStripHtml, uvNote, uvLevelClass, weatherHeroHtml, statusBadge } from "../live.js";

export async function render(root, ctx) {
  root.innerHTML = `
    <div class="page-head">
      <div>
        <p class="eyebrow">Weatheroni engine</p>
        <h1>Weather Intelligence</h1>
        <p class="subtitle">Live current conditions, 24-hour hourly outlook and 7-day forecast from Open-Meteo for ${C.esc(ctx.liveLabel())}. Air quality at the same location is linked below.</p>
      </div>
      <div class="flex">
        <button class="btn small" type="button" id="wRefresh">Refresh live data</button>
        <a class="btn small" href="#/air">Air quality for this area →</a>
      </div>
    </div>
    <div id="wBody">${C.loadingHtml("Loading live weather…")}</div>`;

  const load = async () => {
    const body = root.querySelector("#wBody");
    body.innerHTML = C.loadingHtml("Loading live weather…");
    try {
      const { env, target } = await fetchLive(ctx);
      const units = ctx.units;
      const cur = env.current || {};
      const loc = env.location || {};
      const air = env.airQuality;
      const hour = hourlySlice(env, 24);
      const days = dailySlice(env);
      const sunrise = days[0]?.sunrise, sunset = days[0]?.sunset, uvMax = days[0]?.uvMax;
      const coords = target.place
        ? `${Number(target.lat).toFixed(4)}, ${Number(target.lon).toFixed(4)} · searched place${target.station ? "" : ""}`
        : `${Number(loc.latitude).toFixed(4)}, ${Number(loc.longitude).toFixed(4)} · monitoring station coordinates`;
      const stationBlock = !target.place && target.stationObj
        ? `<div class="note">Showing live weather at the coordinates of <strong>${C.esc(target.stationObj.name)}</strong> (${C.esc(target.stationObj.city)}, ${C.esc(target.stationObj.state)}). Weather is modelled at these coordinates by Open-Meteo; the nearest official weather station can differ.</div>`
        : `<div class="note">Showing live weather for the searched place <strong>${C.esc(loc.name)}${loc.admin1 ? ", " + C.esc(loc.admin1) : ""}</strong>${ctx.activeStation() ? ` · nearest CPCB monitoring station: <strong>${C.esc(ctx.activeStation().name)}</strong>` : ""}.</div>`;

      body.innerHTML = `
        ${stationBlock}
        <section class="hero" style="margin-top:12px">
          <div class="hero-grid" style="grid-template-columns:1.1fr 1fr">
            ${weatherHeroHtml(env, units)}
            <div class="hero-block">
              <div class="label">Location &amp; source</div>
              <div style="font-size:1.15rem;font-weight:750;margin-top:6px">${C.esc(loc.name || "—")}</div>
              <div class="meta">${C.esc([loc.admin1, loc.country].filter(Boolean).join(", "))}</div>
              <div class="meta">Local time: ${C.esc(C.fmtHour(cur.time))} · ${cur.is_day ? "Daytime" : "Night"} · Elevation ${C.num(loc.elevation, 0)} m</div>
              <div class="meta" style="margin-top:8px">${statusBadge(env)}</div>
              <div class="meta" style="font-size:0.78rem;margin-top:8px">Temperature unit: °${units} · change with the °C / °F button in the top bar</div>
            </div>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Current conditions</h2><span class="subtitle">Observed / modelled now · Open-Meteo current values</span></div>
          <div class="grid cols-5">
            <article class="card kpi"><span class="k-label">Feels like</span><span class="k-value">${C.fmtTemp(cur.apparent_temperature, units)}</span><span class="k-sub">Perceived temperature</span></article>
            <article class="card kpi"><span class="k-label">Humidity</span><span class="k-value">${C.num(cur.relative_humidity_2m, 0)}%</span><span class="k-sub">Relative humidity</span></article>
            <article class="card kpi"><span class="k-label">Wind</span><span class="k-value">${C.num(cur.wind_speed_10m, 1)} <span class="small muted">km/h</span></span><span class="k-sub">${C.windDir(cur.wind_direction_10m)} (${C.num(cur.wind_direction_10m, 0)}°)</span></article>
            <article class="card kpi"><span class="k-label">Pressure</span><span class="k-value">${C.num(cur.pressure_msl, 0)} <span class="small muted">hPa</span></span><span class="k-sub">Mean sea-level</span></article>
            <article class="card kpi"><span class="k-label">Cloud cover</span><span class="k-value">${C.num(cur.cloud_cover, 0)}%</span><span class="k-sub">Sky coverage</span></article>
            <article class="card kpi"><span class="k-label">Precipitation</span><span class="k-value">${C.num(cur.precipitation, 1)} <span class="small muted">mm</span></span><span class="k-sub">Current amount</span></article>
            <article class="card kpi ${uvLevelClass(cur.uv_index)}"><span class="k-label">UV index</span><span class="k-value">${C.num(cur.uv_index, 1)}</span><span class="k-sub">${uvNote(cur.uv_index)}</span></article>
            <article class="card kpi"><span class="k-label">Wind gusts</span><span class="k-value">${C.num(cur.wind_gusts_10m, 1)} <span class="small muted">km/h</span></span><span class="k-sub">Peak wind speed</span></article>
            <article class="card kpi"><span class="k-label">Visibility</span><span class="k-value">${cur.visibility !== null && cur.visibility !== undefined ? C.num(cur.visibility / 1000, 1) : "–"} <span class="small muted">km</span></span><span class="k-sub">Horizontal visibility</span></article>
            <article class="card kpi ${air ? "" : "warn"}"><span class="k-label">Air quality · live</span><span class="k-value">${air ? C.num(air.aqi, 0) : "–"}</span><span class="k-sub">${air ? C.esc(air.category) + " · CPCB AQI" : "Unavailable at this location"}</span></article>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Sun &amp; UV</h2><span class="subtitle">Today at this location</span></div>
          <div class="sun-row">
            <div class="sun-item"><span class="s-icon" aria-hidden="true">↗</span><div><div class="s-label">Sunrise</div><div class="s-value">${C.esc(C.fmtHour(sunrise))}</div></div></div>
            <div class="sun-item"><span class="s-icon" aria-hidden="true">↘</span><div><div class="s-label">Sunset</div><div class="s-value">${C.esc(C.fmtHour(sunset))}</div></div></div>
            <div class="sun-item"><span class="s-icon" aria-hidden="true">☼</span><div><div class="s-label">Today's UV max</div><div class="s-value">${C.num(uvMax, 1)} · ${uvNote(uvMax)}</div></div></div>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Hourly forecast</h2><span class="subtitle">Next 24 hours · live Open-Meteo forecast</span></div>
          <div class="card">
            <div class="hourly-strip">${hourlyStripHtml(env, units)}</div>
          </div>
          <div class="grid cols-2" style="margin-top:12px">
            <div class="card"><div class="card-title"><h3>Temperature (next 24 h)</h3><span class="badge forecast">FORECAST</span></div><div class="chart-box short"><canvas id="wTempChart" aria-label="Hourly temperature forecast chart"></canvas></div></div>
            <div class="card"><div class="card-title"><h3>Rain probability &amp; precipitation</h3><span class="badge forecast">FORECAST</span></div><div class="chart-box short"><canvas id="wRainChart" aria-label="Hourly rain probability chart"></canvas></div></div>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>7-day outlook</h2><span class="subtitle">Daily forecast from Open-Meteo</span></div>
          <div class="card"><div class="day-strip">${dailyStripHtml(env, units)}</div></div>
          <div class="card" style="margin-top:12px">
            ${C.tableHtml(
              ["Day", "Condition", `Max (${units})`, `Min (${units})`, "Rain probability", "Rain sum (mm)", "UV max", "Max wind (km/h)"],
              days.map((d, i) => [
                (i === 0 ? "Today · " : "") + C.esc(C.fmtDay(d.time)),
                `${C.weatherSymbol(d.code, 1)} ${C.esc(weatherText(d.code))}`,
                C.num(C.tempValue(d.tmax, units), 1), C.num(C.tempValue(d.tmin, units), 1),
                d.rainProb !== null && d.rainProb !== undefined ? C.num(d.rainProb, 0) + "%" : "–",
                C.num(d.rainSum, 1), C.num(d.uvMax, 1), C.num(d.windMax, 1),
              ]),
              { numeric: [2, 3, 4, 5, 6, 7] }
            )}
          </div>
        </section>

        <div class="note small" style="margin-top:16px">
          Weather data: Open-Meteo forecast API (live, no key). Air-quality values at the same point: CAMS atmospheric model via Open-Meteo, converted to CPCB AQI with 24 h / 8 h averaging.
          Weather and air-quality values are modelled at coordinates (${C.esc(coords)}); they can differ from local official stations. Weather data is shown for information and is not a pollution attribution.
        </div>`;

      // Charts
      const labels = hour.map(h => C.fmtHour(h.time));
      createChart(body.querySelector("#wTempChart"), {
        type: "line",
        data: { labels, datasets: [lineDataset(`Temperature (°${units})`, hour.map(h => C.tempValue(h.temp, units)), "#2dd4bf", { fill: true, fillColor: "rgba(45,212,191,0.14)", tension: 0.35, pointRadius: 2 })] },
        options: { plugins: { legend: { display: false } }, scales: { y: { title: { display: true, text: `°${units}`, color: "#64748b", font: { size: 11 } } } } },
      });
      createChart(body.querySelector("#wRainChart"), {
        type: "bar",
        data: {
          labels,
          datasets: [
            { label: "Rain probability (%)", data: hour.map(h => h.rainProb), backgroundColor: "rgba(96,165,250,0.55)", borderRadius: 4, yAxisID: "y" },
            { label: "Precipitation (mm)", data: hour.map(h => h.precip), type: "line", borderColor: "#38bdf8", borderWidth: 2, pointRadius: 0, tension: 0.3, yAxisID: "y1" },
          ],
        },
        options: {
          plugins: { legend: { position: "bottom" } },
          scales: {
            y: { min: 0, max: 100, title: { display: true, text: "%", color: "#64748b", font: { size: 11 } } },
            y1: { position: "right", beginAtZero: true, grid: { drawOnChartArea: false }, title: { display: true, text: "mm", color: "#64748b", font: { size: 11 } } },
          },
        },
      });
    } catch (error) {
      console.error(error);
      body.innerHTML = C.errorHtml("Live weather is unavailable", error.message || "Open-Meteo could not be reached. No guessed values are shown.");
      body.querySelector("[data-retry]")?.addEventListener("click", load);
    }
  };
  root.querySelector("#wRefresh")?.addEventListener("click", load);
  await load();
}

function weatherText(code) {
  if (code === 0) return "Clear sky";
  if ([1, 2].includes(code)) return "Partly cloudy";
  if (code === 3) return "Overcast";
  if ([45, 48].includes(code)) return "Fog";
  if ([51, 53, 55, 56, 57].includes(code)) return "Drizzle";
  if ([61, 63, 65, 66, 67, 80, 81, 82].includes(code)) return "Rain";
  if ([71, 73, 75, 77, 85, 86].includes(code)) return "Snow";
  if ([95, 96, 99].includes(code)) return "Thunderstorm";
  return "Weather conditions";
}
