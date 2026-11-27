// The three charts on /stats. The server did all the maths (stats.py); this
// file only draws what it was handed in the page's #stats-data JSON.
(() => {
  const POS = { GKP: "#d97706", DEF: "#0d9488", MID: "#4f46e5", FWD: "#e11d48" };
  const css = getComputedStyle(document.documentElement);
  const muted = css.getPropertyValue("--muted").trim();
  const fg = css.getPropertyValue("--fg").trim();

  // One scatter dataset per position, so the legend is also the colour key.
  function byPosition(points, extra = {}) {
    return Object.entries(POS)
      .map(([pos, colour]) => ({
        type: "scatter", label: pos, data: points.filter(p => p.pos === pos),
        backgroundColor: colour + "b3", borderColor: colour, pointRadius: 4, pointHoverRadius: 7,
        ...extra,
      }))
      .filter(d => d.data.length);
  }

  // A reference line drawn as a 2-point line dataset (no plugin needed).
  function refLine(label, from, to, opts = {}) {
    return {
      type: "line", label, data: [from, to], borderColor: muted, borderWidth: 1.5,
      borderDash: [6, 4], pointRadius: 0, pointHoverRadius: 0, fill: false, ...opts,
    };
  }

  function chart(id, datasets, xTitle, yTitle, tooltipLabel, yMin) {
    Chart.defaults.color = muted;
    return new Chart(document.getElementById(id), {
      data: { datasets },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        scales: {
          x: { type: "linear", title: { display: true, text: xTitle } },
          y: { title: { display: true, text: yTitle }, min: yMin },
        },
        plugins: {
          // Reference lines and bands are explained in the text, not the legend.
          legend: { labels: { filter: item => Object.keys(POS).includes(item.text) } },
          tooltip: { filter: item => item.raw && item.raw.name, callbacks: { label: tooltipLabel } },
        },
        onClick: (_e, items) => {
          const hit = items.find(i => i.element.$context.raw && i.element.$context.raw.code);
          if (hit) window.location.href = "/player/" + hit.element.$context.raw.code;
        },
      },
    });
  }

  function draw() {
    const el = document.getElementById("stats-data");
    if (!el || !window.Chart) return;
    const d = JSON.parse(el.textContent);

    // 1. Points vs price: band (filled between lo and hi), then fit line, then players.
    const band = d.value.band;
    if (band.length) {
      chart("value-chart", [
        { type: "line", label: "band-lo", data: band.map(b => ({ x: b.x, y: b.lo })),
          borderColor: "transparent", pointRadius: 0, fill: false },
        { type: "line", label: "95% band", data: band.map(b => ({ x: b.x, y: b.hi })),
          borderColor: "transparent", pointRadius: 0,
          fill: "-1", backgroundColor: "rgba(120, 113, 108, 0.15)" },  // fill down to band-lo
        { type: "line", label: "baseline", data: band.map(b => ({ x: b.x, y: b.fit })),
          borderColor: fg, borderWidth: 2, pointRadius: 0, fill: false },
        ...byPosition(d.value.points),
      ], "Price (£m)", "Total points",
      c => `${c.raw.name} (${c.raw.team}) £${c.raw.x.toFixed(1)}m: ${c.raw.y} pts, baseline ${c.raw.expected}, z = ${c.raw.z}`,
      // The band's lower edge can dip below zero (the straight-line model
      // doesn't know points have a floor); don't stretch the axis to show it.
      Math.min(0, ...d.value.points.map(p => p.y)));
    }

    // 2. Minutes share vs points per 90, dot size = price.
    const m = d.minutes;
    if (m.points.length) {
      const maxY = Math.max(...m.points.map(p => p.y));
      chart("minutes-chart", [
        refLine("60% minutes", { x: 60, y: 0 }, { x: 60, y: maxY }),
        refLine("median pts/90", { x: 0, y: m.median_per90 }, { x: 100, y: m.median_per90 }),
        ...byPosition(m.points, { pointRadius: ctx => {
          const p = ctx.raw; return p && p.price ? Math.max(3, (p.price - 3) * 1.1) : 4;
        } }),
      ], "Share of available minutes played (%)", "Points per 90 minutes",
      c => `${c.raw.name} (${c.raw.team}): ${c.raw.x.toFixed(0)}% of minutes, ${c.raw.y.toFixed(1)} pts/90, ${c.raw.starts} starts`);
    }

    // 3. xGI per 90 vs actual G+A per 90, with the y = x "as expected" line.
    // Players whose gap is unlikely to be luck (p < 0.05) get a dark outline.
    const x = d.xgi.points;
    if (x.length) {
      const top = Math.max(...x.map(p => Math.max(p.x, p.y)));
      chart("xgi-chart", [
        refLine("as expected", { x: 0, y: 0 }, { x: top, y: top }, { borderColor: fg }),
        ...byPosition(x, {
          borderWidth: ctx => (ctx.raw && ctx.raw.p < 0.05 ? 2.5 : 0),
          borderColor: fg,
          pointRadius: ctx => (ctx.raw && ctx.raw.p < 0.05 ? 6 : 4),
        }),
      ], "Expected goal involvements (xG + xA) per 90", "Actual goals + assists per 90",
      c => `${c.raw.name} (${c.raw.team}): ${c.raw.ga} G+A from ${c.raw.xgi} xGI, p = ${c.raw.p}`);
    }
  }
  document.addEventListener("DOMContentLoaded", draw);
})();
