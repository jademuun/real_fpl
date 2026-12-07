// The three charts on /stats. The server did all the maths (stats.py); this
// file only draws what it was handed in the page's #stats-data JSON.
(() => {
  const POS = { GKP: "#d97706", DEF: "#0d9488", MID: "#4f46e5", FWD: "#e11d48" };
  const css = getComputedStyle(document.documentElement);
  const muted = css.getPropertyValue("--muted").trim();
  const fg = css.getPropertyValue("--fg").trim();

  // Highlighting: the server tags a few dots per chart with `hl` ("best" or
  // "mine"); everyone else is drawn faded, so the eye goes to the
  // names. With highlighting off ("none"), nobody is tagged and all dots are
  // drawn the same.
  let highlighting = false;
  const faded = colour => colour + "26";  // hex alpha 0x26 = 15% opacity
  const shown = ctx => !highlighting || (ctx.raw && ctx.raw.hl);

  // One scatter dataset per position, so the legend is also the colour key.
  // Highlighted points go last in each dataset: Chart.js draws in data order,
  // so they land on top of the faded cloud.
  function byPosition(points, extra = {}) {
    return Object.entries(POS)
      .map(([pos, colour]) => ({
        type: "scatter", label: pos,
        data: points.filter(p => p.pos === pos).sort((a, b) => !!a.hl - !!b.hl),
        backgroundColor: ctx => (shown(ctx) ? colour + "b3" : faded(colour)),
        borderColor: ctx => (shown(ctx) ? colour : faded(colour)),
        pointRadius: 4, pointHoverRadius: 7,
        ...extra,
      }))
      .filter(d => d.data.length);
  }

  // A tiny Chart.js plugin: writes the player's name next to each highlighted
  // dot. ("mine" dots get a ring too, so the squad stands out in any colour.)
  // Names in a crowded corner would print on top of each other, so each one
  // tries four spots (right, left, above, below) and takes the first that
  // doesn't overlap a name already placed. If none is free, the name is
  // skipped: the dot is still coloured, and hovering it shows who it is.
  const labels = {
    id: "hlLabels",
    afterDatasetsDraw(chart) {
      const { ctx, chartArea: area } = chart;
      ctx.save();
      ctx.font = "11px system-ui, sans-serif";
      ctx.textBaseline = "middle";
      const taken = [];
      const overlaps = b => taken.some(t =>
        b.x < t.x + t.w && t.x < b.x + b.w && b.y < t.y + t.h && t.y < b.y + b.h);
      const inside = b => b.x >= area.left && b.x + b.w <= area.right
        && b.y >= area.top - 4 && b.y + b.h <= area.bottom + 4;
      chart.data.datasets.forEach((ds, i) => {
        if (ds.type !== "scatter") return;
        chart.getDatasetMeta(i).data.forEach((el, j) => {
          const p = ds.data[j];
          if (!p || !p.hl) return;
          if (p.hl === "mine") {
            ctx.strokeStyle = fg; ctx.lineWidth = 2;
            ctx.beginPath(); ctx.arc(el.x, el.y, 7, 0, 2 * Math.PI); ctx.stroke();
          }
          const w = ctx.measureText(p.name).width, h = 12;
          const spots = [
            { x: el.x + 8, y: el.y - h / 2 },            // right
            { x: el.x - 8 - w, y: el.y - h / 2 },        // left
            { x: el.x - w / 2, y: el.y - 8 - h },        // above
            { x: el.x - w / 2, y: el.y + 8 },            // below
          ].map(b => ({ ...b, w, h }));
          const spot = spots.find(b => inside(b) && !overlaps(b));
          if (!spot) return;
          taken.push(spot);
          ctx.fillStyle = fg;
          ctx.fillText(p.name, spot.x, spot.y + h / 2);
        });
      });
      ctx.restore();
    },
  };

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
      plugins: [labels],
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        scales: {
          x: { type: "linear", title: { display: true, text: xTitle } },
          y: { title: { display: true, text: yTitle }, min: yMin },
        },
        plugins: {
          // Reference lines and bands are explained in the text, not the legend.
          // Swatches drawn from POS directly: the datasets' colours are
          // functions of each point (faded or not), which the legend can't use.
          legend: { labels: {
            filter: item => Object.keys(POS).includes(item.text),
            generateLabels: c => Chart.defaults.plugins.legend.labels.generateLabels(c)
              .map(l => (POS[l.text] ? { ...l, fillStyle: POS[l.text] + "b3", strokeStyle: POS[l.text] } : l)),
          } },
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
    highlighting = d.hl !== "none";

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
      ], `Share of minutes in his club's last ${m.recent_n} matches (%)`, "Points per 90 minutes (season)",
      c => `${c.raw.name} (${c.raw.team}): ${c.raw.x.toFixed(0)}% of recent minutes (${(c.raw.season_share ?? 0).toFixed(0)}% this season), ${c.raw.y.toFixed(1)} pts/90`
        + (c.raw.flagged_out ? `, ${c.raw.flagged_out} match(es) missed while flagged out` : ""));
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
