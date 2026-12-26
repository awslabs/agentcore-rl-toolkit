// Behaviour for the post's interactive figures.
// 1. Step-through figures: a div.fig-dynamic with an inline SVG whose parts carry data-id, and a
//    JSON block (type application/json, class fig-data) holding {hint, steps, info}. Elements with
//    data-goto="N" jump to step N; an ol.fig-steps whose data-fig names the figure's id is kept in sync.
// 2. The learning chart: a div.fig-chart whose table[data-chart] blocks hold the numbers.
(function () {
  "use strict";
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function activate(el, label, handler) {
    el.setAttribute("tabindex", "0");
    el.setAttribute("role", "button");
    el.setAttribute("aria-label", label);
    el.addEventListener("click", (e) => { e.stopPropagation(); handler(); });
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.stopPropagation(); handler(); }
    });
  }

  function controlBar(count, labelFor) {
    const controls = document.createElement("div");
    controls.className = "fig-controls";
    controls.innerHTML =
      '<button type="button" class="fig-play" aria-label="Play">▶ Play</button>' +
      '<button type="button" class="fig-prev" aria-label="Previous step">‹</button>' +
      '<span class="fig-dots" role="tablist"></span>' +
      '<button type="button" class="fig-next" aria-label="Next step">›</button>' +
      '<button type="button" class="fig-all">Show all</button>';
    const dots = controls.querySelector(".fig-dots");
    for (let i = 0; i < count; i++) {
      const dot = document.createElement("button");
      dot.type = "button";
      dot.setAttribute("role", "tab");
      const [text, title] = labelFor(i);
      dot.textContent = text;
      dot.title = title;
      dots.appendChild(dot);
    }
    return controls;
  }

  function setupFigure(root) {
    const data = JSON.parse(root.querySelector(".fig-data").textContent);
    const steps = data.steps, info = data.info || {};
    const parts = Array.from(root.querySelectorAll("[data-id]"));
    const states = Array.from(root.querySelectorAll("[data-state]"));
    const defaults = Object.fromEntries(states.map((el) => [el.dataset.state, el.textContent]));
    const list = root.id ? document.querySelector('.fig-steps[data-fig="' + root.id + '"]') : null;
    const items = list ? Array.from(list.children) : [];
    root.classList.add("enhanced");
    if (list) list.classList.add("linked");

    const controls = controlBar(steps.length, (i) => [String(i + 1), steps[i].title]);
    const dots = controls.querySelector(".fig-dots");
    const panel = document.createElement("div");
    panel.className = "fig-panel";
    panel.setAttribute("aria-live", "polite");
    root.querySelector("svg").after(controls, panel);

    let current = -1, timer = null;

    function setPanel(title, text) {
      panel.replaceChildren();
      if (title) { const s = document.createElement("strong"); s.textContent = title; panel.appendChild(s); }
      const t = document.createElement("span");
      t.textContent = text;
      panel.appendChild(t);
    }

    function applyState(state) {
      states.forEach((el) => {
        const key = el.dataset.state;
        el.textContent = state && key in state ? state[key] : defaults[key];
        const flag = state && state[key + ":flag"];
        el.closest("g")?.classList.toggle("flag", Boolean(flag));
      });
    }

    function show(i) {
      current = i;
      const step = steps[i];
      root.classList.add("stepping");
      const active = new Set(step.active);
      parts.forEach((el) => el.classList.toggle("on", active.has(el.dataset.id)));
      root.querySelectorAll(".picked").forEach((p) => p.classList.remove("picked"));
      applyState(step.state);
      Array.from(dots.children).forEach((d, k) => d.setAttribute("aria-selected", String(k === i)));
      items.forEach((li, k) => li.classList.toggle("active", k === i));
      setPanel(`${i + 1}. ${step.title}`, step.text);
    }

    function showAll() {
      stop();
      current = -1;
      root.classList.remove("stepping");
      parts.forEach((el) => el.classList.remove("on"));
      root.querySelectorAll(".picked").forEach((p) => p.classList.remove("picked"));
      applyState(null);
      Array.from(dots.children).forEach((d) => d.setAttribute("aria-selected", "false"));
      items.forEach((li) => li.classList.remove("active"));
      setPanel("", data.hint || "Step through the figure, or click a component for details.");
    }

    function stop() {
      if (timer) { clearInterval(timer); timer = null; }
      controls.querySelector(".fig-play").textContent = "▶ Play";
    }

    const go = (i) => { stop(); show(i); };
    Array.from(dots.children).forEach((dot, i) => dot.addEventListener("click", () => go(i)));
    controls.querySelector(".fig-prev").addEventListener("click", () => go(current <= 0 ? steps.length - 1 : current - 1));
    controls.querySelector(".fig-next").addEventListener("click", () => go((current + 1) % steps.length));
    controls.querySelector(".fig-all").addEventListener("click", showAll);
    controls.querySelector(".fig-play").addEventListener("click", (event) => {
      if (timer) { stop(); return; }
      event.currentTarget.textContent = "❚❚ Pause";
      show((current + 1) % steps.length);
      timer = setInterval(() => show((current + 1) % steps.length), reduceMotion ? 6000 : 3800);
    });

    root.querySelectorAll("[data-info]").forEach((el) => {
      const entry = info[el.dataset.info];
      if (!entry) return;
      el.classList.add("clickable");
      activate(el, entry.title, () => {
        stop();
        root.querySelectorAll(".picked").forEach((p) => p.classList.remove("picked"));
        el.classList.add("picked");
        setPanel(entry.title, entry.text);
      });
    });
    root.querySelectorAll("[data-goto]").forEach((el) => {
      const i = Number(el.dataset.goto) - 1;
      if (steps[i]) activate(el, `Step ${i + 1}: ${steps[i].title}`, () => go(i));
    });
    items.forEach((li, i) => {
      if (!steps[i]) return;
      li.setAttribute("tabindex", "0");
      li.addEventListener("click", (e) => { if (!e.target.closest("a")) go(i); });
      li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(i); } });
    });

    showAll();
  }

  // ---------------------------------------------------------------- learning chart
  const NS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs, parent) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
    if (parent) parent.appendChild(el);
    return el;
  }
  function svgText(parent, x, y, str, attrs) {
    const t = svgEl("text", Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  function niceStep(range) {
    const raw = range / 4, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
    return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * mag;
  }
  function niceDomain(lo, hi) {
    const step = niceStep(hi - lo || Math.abs(hi) || 1);
    let a = Math.floor(lo / step + 1e-9) * step, b = Math.ceil(hi / step - 1e-9) * step;
    if (lo - a < step * 0.05) a -= step;  // keep points off the baseline and the top edge
    if (b - hi < step * 0.05) b += step;
    return [a, b, step];
  }
  function readTable(table) {
    const heads = Array.from(table.tHead.rows[0].cells).slice(1);
    return {
      title: table.dataset.title || table.tHead.rows[0].cells[0].textContent.trim(),
      xlabel: table.dataset.xlabel || "",
      empty: table.dataset.empty || "",
      decimals: Number(table.dataset.decimals || 1),
      unit: table.dataset.unit || "",
      xs: heads.map((th) => Number(th.dataset.x)),
      xticks: table.dataset.xticks ? table.dataset.xticks.split(",").map(Number) : null,
      sdDecimals: Number(table.dataset.sdDecimals || table.dataset.decimals || 1),
      log: table.dataset.scale === "log",
      ymin: table.dataset.ymin != null ? Number(table.dataset.ymin) : null,
      steps: heads.map((th) => Number(th.dataset.step ?? th.dataset.x)),
      heads: heads.map((th) => th.textContent.trim()),
      series: Array.from(table.tBodies[0].rows).map((tr) => ({
        key: tr.dataset.series,
        name: tr.cells[0].textContent.trim(),
        short: tr.dataset.short || tr.cells[0].textContent.trim(),
        style: tr.dataset.style || "",
        decimals: tr.dataset.decimals != null ? Number(tr.dataset.decimals) : null,
        // A cell reads "0.00593" or "0.00593 ± 0.0222"; the first number is the point, data-sd (if any) the bar.
        values: Array.from(tr.cells).slice(1).map((td) => parseFloat(td.textContent)),
        sds: Array.from(tr.cells).slice(1).map((td) => (td.dataset.sd ? Number(td.dataset.sd) : null)),
      })),
    };
  }

  function setupChart(root) {
    // data-tables="#id": the tables live in a shared data-table block (combined figures), not inside this chart.
    const scope = root.dataset.tables ? document.querySelector(root.dataset.tables) : root;
    const panels = Array.from(scope.querySelectorAll('table[data-chart]:not([data-chart="bars"])')).map(readTable);
    const svg = root.querySelector("svg.chart");
    if (!panels.length || !svg) return;
    const legend = root.querySelector(".chart-legend");
    const tip = root.querySelector(".chart-tip");
    const details = root.querySelector("details.chart-table");
    const frames = Array.from(new Set(panels.flatMap((p) => p.steps))).sort((a, b) => a - b);
    const last = frames.length - 1;
    const color = (key) => `var(--series-${key})`;
    const fmt = (p, v, s) => v.toFixed(s && s.decimals != null ? s.decimals : p.decimals) + p.unit;
    let frame = last, timer = null, width = 0;

    root.classList.add("enhanced");
    if (details) details.open = false;
    // One colour key per series; with data-legend-styles="mean|max", rows marked data-style use the second style
    // (dashed), and the legend adds neutral keys for the two styles.
    const styles = root.dataset.legendStyles ? root.dataset.legendStyles.split("|") : null;
    if (legend) panels[0].series.filter((s) => !s.style).forEach((s) => {
      const item = document.createElement("span");
      const key = document.createElement("i");
      key.style.background = color(s.key);
      item.append(key, document.createTextNode(styles ? s.name.replace(/, [^,]*$/, "") : s.name));
      legend.appendChild(item);
    });
    if (legend && styles) styles.forEach((name, k) => {
      const item = document.createElement("span");
      const key = document.createElement("i");
      key.className = k ? "k-style dashed" : "k-style";
      item.append(key, document.createTextNode(name));
      legend.appendChild(item);
    });

    // data-static on the figure: all points at once, no step-through controls.
    const isStatic = root.hasAttribute("data-static");
    const controls = isStatic ? null : controlBar(frames.length, (i) => [String(frames[i]), `Through step ${frames[i]}`]);
    const dots = controls ? controls.querySelector(".fig-dots") : document.createElement("div");
    const status = document.createElement("p");
    if (controls) {
      const label = document.createElement("span");
      label.className = "fig-label";
      label.textContent = "step";
      dots.before(label);
      status.className = "chart-status";
      status.setAttribute("aria-live", "polite");
      svg.after(controls, status);
    }

    function hideTip() {
      tip.style.display = "none";
      svg.querySelectorAll(".c-cross").forEach((c) => c.style.visibility = "hidden");
    }

    function showTip(p, j, cross, x, top) {
      cross.setAttribute("x1", x); cross.setAttribute("x2", x);
      cross.style.visibility = "visible";
      tip.replaceChildren();
      const head = document.createElement("div");
      head.className = "x";
      head.textContent = p.heads[j];
      tip.appendChild(head);
      p.series.forEach((s) => {
        const row = document.createElement("div");
        const key = document.createElement("span");
        key.className = "key";
        key.style.background = color(s.key);
        const val = document.createElement("b");
        val.textContent = fmt(p, s.values[j], s) + (s.sds[j] != null ? ` ± ${s.sds[j].toFixed(p.sdDecimals)}` : "");
        const name = document.createElement("span");
        name.className = "n";
        name.textContent = s.name;
        row.append(key, val, name);
        tip.appendChild(row);
      });
      tip.style.display = "block";
      const box = svg.getBoundingClientRect(), outer = root.getBoundingClientRect();
      const scale = box.width / width;
      let left = box.left - outer.left + x * scale + 12;
      if (left + tip.offsetWidth > outer.width - 8) left = box.left - outer.left + x * scale - tip.offsetWidth - 12;
      tip.style.left = `${left}px`;
      tip.style.top = `${box.top - outer.top + top * scale}px`;
    }

    function drawPanel(p, ox, oy, pw, ph, upto, animate) {
      const g = svgEl("g", {}, svg);
      // Many steps and a narrow panel, bars around the points or more than two series: no end labels (the legend
      // carries identity), so the plot gets the full width.
      const dense = p.xs.length > 8 && (pw < 520 || p.series.length > 2 || p.series.some((s) => s.sds.some((v) => v != null)));
      const L = ox + 52, T = oy + 44, B = oy + ph - 54;
      const vals = p.series.flatMap((s) => s.values.map((v, j) => v + (s.sds[j] || 0)));
      let ylo, yhi, ystep, sy, ticks;
      if (p.log) {  // 1-2-5 bounds around the data; ticks at the bounds and every power of ten between them
        const nice125 = (v, up) => {
          const e = Math.floor(Math.log10(v)), c = [1, 2, 5, 10].map((m) => m * Math.pow(10, e));
          return up ? c.find((x) => x >= v * (1 - 1e-9)) : c.slice().reverse().find((x) => x <= v * (1 + 1e-9));
        };
        ylo = nice125(Math.min(...vals), false); yhi = nice125(Math.max(...vals), true);
        sy = (v) => B - ((Math.log10(v) - Math.log10(ylo)) / (Math.log10(yhi) - Math.log10(ylo))) * (B - T);
        ticks = [ylo];
        for (let e = Math.ceil(Math.log10(ylo) + 1e-9); Math.pow(10, e) < yhi * (1 - 1e-9); e++) if (Math.pow(10, e) > ylo * (1 + 1e-9)) ticks.push(Math.pow(10, e));
        ticks.push(yhi);
      } else {
        [ylo, yhi, ystep] = niceDomain(p.ymin != null ? p.ymin : Math.min(...vals), Math.max(...vals));
        if (p.ymin != null) ylo = p.ymin;
        sy = (v) => B - ((v - ylo) / (yhi - ylo)) * (B - T);
      }
      // A static chart leaves no room for end labels that would collide anyway (an animated one keeps the room, so the
      // plot does not jump between frames).
      const lastVals = p.series.map((s) => s.values[s.values.length - 1]);
      const endsApart = lastVals.every((a, i) => lastVals.every((b, k) => k <= i || Math.abs(sy(a) - sy(b)) >= 15));
      const R = ox + pw - (dense || (isStatic && !endsApart) ? 14 : 126);
      const xmin = Math.min(...p.xs), xmax = Math.max(...p.xs);
      const sx = (x) => L + 10 + ((x - xmin) / (xmax - xmin || 1)) * (R - L - 20);
      const tickDecimals = p.log ? 0 : Math.max(0, -Math.floor(Math.log10(ystep) + 1e-9)) + (ystep / Math.pow(10, Math.floor(Math.log10(ystep))) === 2.5 ? 1 : 0);

      svgText(g, ox + 4, oy + 20, p.title, { class: "c-title" });
      if (!p.log) ticks = Array.from({ length: Math.round((yhi - ylo) / ystep) + 1 }, (_, k) => ylo + k * ystep);
      ticks.forEach((v, k) => {
        const y = sy(v), label = p.log ? String(Number(v.toPrecision(3))) : v.toFixed(tickDecimals);
        if (k > 0) svgEl("line", { x1: L, x2: R, y1: y, y2: y, class: "c-grid" }, g);
        svgText(g, L - 8, y + 4, label + p.unit, { class: "c-tick", "text-anchor": "end" });
      });
      svgEl("line", { x1: L, x2: R, y1: B, y2: B, class: "c-axis" }, g);
      (p.xticks || p.xs).forEach((x) => svgText(g, sx(x), B + 18, String(x), { class: "c-tick", "text-anchor": "middle" }));

      svgText(g, (L + R) / 2, B + 40, p.xlabel, { class: "c-xlabel", "text-anchor": "middle" });

      const n = p.steps.filter((s) => s <= upto).length;
      const fresh = animate && p.steps[n - 1] === upto;  // this frame added a point to this panel
      if (n === 0 && p.empty) svgText(g, (L + R) / 2, (T + B) / 2, p.empty, { class: "c-empty", "text-anchor": "middle" });
      // With standard-deviation bars, the series sit side by side at each step so their bars do not overlap.
      const hasSd = p.series.some((s) => s.sds.some((v) => v != null));
      const dodge = (i) => (hasSd ? (i - (p.series.length - 1) / 2) * 7 : 0);
      const pts = p.series.map((s, i) => s.values.slice(0, n).map((v, j) => [sx(p.xs[j]) + dodge(i), sy(v)]));
      p.series.forEach((s, i) => pts[i].forEach(([x], j) => {
        const sd = s.sds[j];
        if (sd == null) return;
        const v = s.values[j], y1 = sy(v + sd), y2 = sy(Math.max(ylo, v - sd));
        const bar = svgEl("path", { d: `M${x - 3},${y1} L${x + 3},${y1} M${x},${y1} L${x},${y2}`, class: "c-sd" }, g);
        bar.style.stroke = color(s.key);
      }));
      const line = (ps) => "M" + ps.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" L");
      p.series.forEach((s, i) => {
        const ps = pts[i];
        const settled = fresh ? ps.slice(0, -1) : ps;
        if (settled.length > 1) svgEl("path", { d: line(settled), class: "c-line" + (s.style ? " dashed" : "") }, g).style.stroke = color(s.key);
        if (fresh && ps.length > 1) {
          const seg = svgEl("path", { d: line(ps.slice(-2)), class: "c-line c-new" }, g);
          seg.style.stroke = color(s.key);
          const len = seg.getTotalLength();
          seg.style.strokeDasharray = len;
          seg.style.strokeDashoffset = len;
        }
      });
      p.series.forEach((s, i) => pts[i].forEach(([x, y], j) => {
        const dot = svgEl("circle", { cx: x, cy: y, r: 4.5, class: "c-dot" + (s.style ? " hollow" : "") + (fresh && j === n - 1 ? " c-dot-new" : "") }, g);
        if (s.style) dot.style.stroke = color(s.key); else dot.style.fill = color(s.key);
      }));

      // Direct labels at the newest point, unless the two would collide (then the legend carries identity).
      if (n > 0 && !dense) {
        const ends = p.series.map((s, i) => ({ s, y: pts[i][n - 1][1], x: pts[i][n - 1][0] }));
        const apart = ends.every((a, i) => ends.every((b, k) => k <= i || Math.abs(a.y - b.y) >= 15));
        if (apart) ends.forEach(({ s, x, y }) => {
          const t = svgText(g, x + 10, y + 4, "", { class: "c-end" + (fresh ? " c-dot-new" : "") });
          svgEl("tspan", {}, t).textContent = s.short + " ";
          const v = svgEl("tspan", { class: "v" }, t);
          v.textContent = fmt(p, s.values[n - 1], s);
        });
      }

      // Hover and keyboard layer: a crosshair that snaps to the nearest shown point.
      const cross = svgEl("line", { y1: T, y2: B, class: "c-cross" }, g);
      const hit = svgEl("rect", { x: L - 6, y: T - 6, width: R - L + 12, height: B - T + 12, class: "c-hit", tabindex: "0",
        role: "img", "aria-label": `${p.title}: use the arrow keys to read each point` }, g);
      svgEl("rect", { x: L - 6, y: T - 6, width: R - L + 12, height: B - T + 12, class: "c-focus" }, g);
      let at = n - 1;
      const point = (j) => { at = j; showTip(p, j, cross, sx(p.xs[j]), T); };
      const nearest = (evt) => {
        const box = svg.getBoundingClientRect();
        const x = ((evt.clientX - box.left) / box.width) * width;
        let best = 0;
        for (let j = 1; j < n; j++) if (Math.abs(sx(p.xs[j]) - x) < Math.abs(sx(p.xs[best]) - x)) best = j;
        return best;
      };
      hit.addEventListener("pointermove", (evt) => { if (n) point(nearest(evt)); });
      hit.addEventListener("pointerleave", hideTip);
      hit.addEventListener("focus", () => { if (n) point(Math.max(0, Math.min(at, n - 1))); });
      hit.addEventListener("blur", hideTip);
      hit.addEventListener("keydown", (e) => {
        if (!n) return;
        if (e.key === "ArrowRight") { e.preventDefault(); point(Math.min(n - 1, at + 1)); }
        if (e.key === "ArrowLeft") { e.preventDefault(); point(Math.max(0, at - 1)); }
      });
    }

    function render(f, animate) {
      frame = f;
      width = Math.max(320, Math.round(svg.getBoundingClientRect().width || root.clientWidth));
      const cols = panels.length === 1 ? 1 : width >= 700 ? 2 : 1, pw = width / cols, ph = 300;
      const rows = Math.ceil(panels.length / cols);
      svg.setAttribute("viewBox", `0 0 ${width} ${rows * ph}`);
      svg.replaceChildren();
      hideTip();
      panels.forEach((p, i) => drawPanel(p, (i % cols) * pw, Math.floor(i / cols) * ph, pw, ph, frames[f], animate && !reduceMotion));
      Array.from(dots.children).forEach((d, k) => d.setAttribute("aria-selected", String(k === f && timer !== null)));
      status.textContent = f === last ? `All ${frames[last]} training steps.` : `Through training step ${frames[f]} of ${frames[last]}.`;
    }

    function stop() {
      if (timer) { clearInterval(timer); timer = null; }
      controls.querySelector(".fig-play").textContent = "▶ Play";
    }
    render(last, false);
    if ("ResizeObserver" in window) {
      new ResizeObserver(() => {
        const w = Math.round(svg.getBoundingClientRect().width);
        if (w && Math.abs(w - width) > 2) render(frame, false);
      }).observe(root);
    }
    if (!controls) return;
    const go = (f, animate) => { stop(); render(f, animate); Array.from(dots.children).forEach((d, k) => d.setAttribute("aria-selected", String(k === f))); };
    Array.from(dots.children).forEach((dot, k) => dot.addEventListener("click", () => go(k, k === frame + 1)));
    controls.querySelector(".fig-prev").addEventListener("click", () => go(Math.max(0, frame - 1), false));
    controls.querySelector(".fig-next").addEventListener("click", () => go(Math.min(last, frame + 1), frame < last));
    controls.querySelector(".fig-all").addEventListener("click", () => go(last, false));
    controls.querySelector(".fig-play").addEventListener("click", (event) => {
      if (timer) { stop(); return; }
      event.currentTarget.textContent = "❚❚ Pause";
      timer = setInterval(() => {
        if (frame >= last) { stop(); return; }
        render(frame + 1, true);
        Array.from(dots.children).forEach((d, k) => d.setAttribute("aria-selected", String(k === frame)));
      }, reduceMotion ? 2500 : 1400);
      render(0, false);
      Array.from(dots.children).forEach((d, k) => d.setAttribute("aria-selected", String(k === 0)));
    });
  }

  // ---------------------------------------------------------------- grouped bar chart
  // table[data-chart="bars"]: one row per group, one column per series; a column whose header has
  // data-role="reference" is drawn as a dashed line across its group instead of a bar.
  function setupBars(root) {
    const scope = root.dataset.tables ? document.querySelector(root.dataset.tables) : root;
    const table = scope.querySelector('table[data-chart="bars"]');
    const svg = root.querySelector("svg.chart");
    if (!table || !svg) return;
    const legend = root.querySelector(".chart-legend");
    const tip = root.querySelector(".chart-tip");
    const details = root.querySelector("details.chart-table");
    const series = Array.from(table.tHead.rows[0].cells).slice(1).map((th, col) => ({
      key: th.dataset.series, name: th.textContent.trim(), ref: th.dataset.role === "reference", col }));
    const groups = Array.from(table.tBodies[0].rows).map((tr) => ({
      label: tr.cells[0].dataset.label || tr.cells[0].textContent.trim(),
      note: tr.cells[0].dataset.note || "",
      noteShort: tr.cells[0].dataset.noteShort || tr.cells[0].dataset.note || "",
      full: tr.cells[0].textContent.trim(),
      // A cell reads "85.1%" or "85.1% ± 1.2"; the first number is the bar, data-sd (if any) the error bar.
      values: Array.from(tr.cells).slice(1).map((td) => parseFloat(td.textContent)),
      sds: Array.from(tr.cells).slice(1).map((td) => (td.dataset.sd ? Number(td.dataset.sd) : null)),
    }));
    const decimals = Number(table.dataset.decimals || 1), unit = table.dataset.unit || "";
    const ymax = Number(table.dataset.max || Math.max(...groups.flatMap((g) => g.values)));
    const fmt = (v) => v.toFixed(decimals) + unit;
    const fmtSd = (grp, col) => fmt(grp.values[col]) + (grp.sds[col] != null ? ` ± ${grp.sds[col].toFixed(decimals)}` : "");
    const color = (key) => `var(--series-${key})`;
    const bars = series.filter((s) => !s.ref), ref = series.find((s) => s.ref);
    let width = 0;

    root.classList.add("enhanced");
    if (details) details.open = false;
    if (legend) bars.forEach((s) => {
      const item = document.createElement("span"), key = document.createElement("i");
      key.className = "k-bar";
      key.style.background = color(s.key);
      item.append(key, document.createTextNode(s.name));
      legend.appendChild(item);
    });
    if (legend && ref) {
      const item = document.createElement("span"), key = document.createElement("i");
      key.className = "k-ref";
      item.append(key, document.createTextNode(ref.name));
      legend.appendChild(item);
    }

    const hideTip = () => { tip.style.display = "none"; };
    function showTip(grp, x) {
      tip.replaceChildren();
      const head = document.createElement("div");
      head.className = "x";
      head.textContent = grp.full;
      tip.appendChild(head);
      [...bars, ...(ref ? [ref] : [])].forEach((s) => {
        const row = document.createElement("div"), key = document.createElement("span");
        key.className = "key" + (s.ref ? " ref" : "");
        if (!s.ref) key.style.background = color(s.key);
        const val = document.createElement("b");
        val.textContent = fmtSd(grp, s.col);
        const name = document.createElement("span");
        name.className = "n";
        name.textContent = s.name;
        row.append(key, val, name);
        tip.appendChild(row);
      });
      tip.style.display = "block";
      const box = svg.getBoundingClientRect(), outer = root.getBoundingClientRect(), scale = box.width / width;
      let left = box.left - outer.left + x * scale + 12;
      if (left + tip.offsetWidth > outer.width - 8) left = box.left - outer.left + x * scale - tip.offsetWidth - 12;
      tip.style.left = `${left}px`;
      tip.style.top = `${box.top - outer.top + 28 * scale}px`;
    }

    function render() {
      width = Math.max(320, Math.round(svg.getBoundingClientRect().width || root.clientWidth));
      // With a title (data-title), the same vertical layout as a line-chart panel, so the two align side by side.
      const title = table.dataset.title;
      const H = title ? 300 : 250, L = 42, R = width - 8, T = title ? 44 : 22, B = H - (title ? 54 : 48);
      svg.setAttribute("viewBox", `0 0 ${width} ${H}`);
      svg.replaceChildren();
      hideTip();
      const g = svgEl("g", {}, svg);
      if (title) svgText(g, 4, 20, title, { class: "c-title" });
      const sy = (v) => B - (v / ymax) * (B - T);
      const step = niceStep(ymax);
      for (let k = 0; k * step <= ymax + 1e-9; k++) {
        const v = k * step, y = sy(v);
        if (k > 0) svgEl("line", { x1: L, x2: R, y1: y, y2: y, class: "c-grid" }, g);
        svgText(g, L - 8, y + 4, `${Math.round(v)}${unit}`, { class: "c-tick", "text-anchor": "end" });
      }
      const slot = (R - L) / groups.length, narrow = slot < 140, bw = 24, gap = 14;
      const total = bars.length * bw + (bars.length - 1) * gap, half = total / 2 + 10;
      groups.forEach((grp, gi) => {
        const cx = L + slot * (gi + 0.5);
        bars.forEach((s, k) => {
          const v = grp.values[s.col], x = cx - total / 2 + k * (bw + gap), y = sy(v), r = Math.min(4, B - y);
          const bar = svgEl("path", { d: `M${x},${B} L${x},${y + r} Q${x},${y} ${x + r},${y} L${x + bw - r},${y} Q${x + bw},${y} ${x + bw},${y + r} L${x + bw},${B} Z` }, g);
          bar.style.fill = color(s.key);
          const sd = grp.sds[s.col];
          let top = y;
          if (sd != null) {  // error bar: mean ± SD over runs, drawn over the bar
            const xm = x + bw / 2, y1 = sy(v + sd), y2 = sy(Math.max(0, v - sd));
            svgEl("line", { x1: xm, x2: xm, y1, y2, class: "c-err" }, g);
            svgEl("line", { x1: xm - 4, x2: xm + 4, y1, y2: y1, class: "c-err" }, g);
            svgEl("line", { x1: xm - 4, x2: xm + 4, y1: y2, y2, class: "c-err" }, g);
            top = Math.min(y, y1);
          }
          svgText(g, x + bw / 2, top - 6, fmt(v), { class: narrow ? "c-val small" : "c-val", "text-anchor": "middle" });
        });
        if (ref) {
          const v = grp.values[ref.col], y = sy(v);
          svgEl("line", { x1: cx - half, x2: cx + half, y1: y, y2: y, class: "c-ref" }, g);
          const label = fmt(v), room = Math.min(gi < groups.length - 1 ? cx + slot - half - 8 : width - 4, width - 4);
          if (cx + half + 6 + label.length * 6.6 < room) svgText(g, cx + half + 6, y + 4, label, { class: "c-reflabel" });
        }
        svgText(g, cx, B + 20, grp.label, { class: narrow ? "c-group small" : "c-group", "text-anchor": "middle" });
        if (grp.note) svgText(g, cx, B + 37, narrow ? grp.noteShort : grp.note, { class: "c-tick", "text-anchor": "middle" });
        const hit = svgEl("rect", { x: cx - slot / 2 + 4, y: T - 6, width: slot - 8, height: B - T + 6, class: "c-hit", tabindex: "0", role: "img",
          "aria-label": `${grp.full}: ` + series.map((s) => `${s.name} ${fmtSd(grp, s.col)}`).join(", ") }, g);
        svgEl("rect", { x: cx - slot / 2 + 4, y: T - 6, width: slot - 8, height: B - T + 6, class: "c-focus" }, g);
        hit.addEventListener("pointermove", () => showTip(grp, cx + half));
        hit.addEventListener("pointerleave", hideTip);
        hit.addEventListener("focus", () => showTip(grp, cx + half));
        hit.addEventListener("blur", hideTip);
      });
      svgEl("line", { x1: L, x2: R, y1: B, y2: B, class: "c-axis" }, g);
    }

    render();
    if ("ResizeObserver" in window) {
      new ResizeObserver(() => {
        const w = Math.round(svg.getBoundingClientRect().width);
        if (w && Math.abs(w - width) > 2) render();
      }).observe(root);
    }
  }

  document.querySelectorAll(".fig-dynamic").forEach(setupFigure);
  document.querySelectorAll(".fig-chart").forEach((el) => (el.dataset.kind === "bars" ? setupBars : setupChart)(el));
  // Combined figures (.fig-combo): sub-charts side by side, one legend and one data-table block for both.
  document.querySelectorAll(".fig-combo").forEach((el) => {
    el.classList.add("enhanced");
    const d = el.querySelector(":scope > details.chart-table");
    if (d) d.open = false;
  });
})();
