/* 蒸馏看板前端逻辑: 纯原生 JS, SVG 手绘图表, 2s 轮询。 */
"use strict";

const $ = (s) => document.querySelector(s);
const COLORS = { loss: "#1e3a5f", soft_loss: "#2563eb", hard_loss: "#f59e0b",
                 read: "#16a34a", compute: "#dc2626" };

let state = { config: null, classNames: [], caches: [], runs: [] };
let events = [];

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.json();
}

function fmtBytes(n) {
  if (n == null) return "-";
  if (n < 1024) return n + " B";
  if (n < 1024 ** 2) return (n / 1024).toFixed(1) + " KB";
  return (n / 1024 ** 2).toFixed(2) + " MB";
}
function pct(x) { return (x * 100).toFixed(1) + "%"; }
function esc(s) { return String(s).replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c])); }

/* ------------------------------------------------------------ 折线图 */

function lineChart(el, series, opts = {}) {
  const W = opts.width || 900, H = opts.height || 240, P = 42;
  if (!series[0] || !series[0].data.length) { el.innerHTML = '<p class="muted">暂无数据</p>'; return; }
  const allY = series.flatMap(s => s.data.map(d => d.y));
  const allX = series.flatMap(s => s.data.map(d => d.x));
  const minX = Math.min(...allX), maxX = Math.max(...allX);
  let minY = Math.min(0, ...allY), maxY = Math.max(...allY);
  if (maxY === minY) maxY = minY + 1;
  const sx = (x) => P + (x - minX) / Math.max(1, maxX - minX) * (W - 2 * P);
  const sy = (y) => H - P - (y - minY) / (maxY - minY) * (H - 2 * P);
  const ticks = 4;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">`;
  for (let i = 0; i <= ticks; i++) {
    const yv = minY + (maxY - minY) * i / ticks, yy = sy(yv);
    svg += `<line x1="${P}" y1="${yy}" x2="${W - P}" y2="${yy}" stroke="#e5e7eb"/>`;
    svg += `<text x="${P - 6}" y="${yy + 4}" text-anchor="end" class="tooltip">${yv.toFixed(3)}</text>`;
  }
  svg += `<text x="${P}" y="${H - 8}" class="tooltip">${esc(opts.xLabel || "")}</text>`;
  for (const s of series) {
    const pts = s.data.map(d => `${sx(d.x).toFixed(1)},${sy(d.y).toFixed(1)}`).join(" ");
    svg += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="1.8"/>`;
    const last = s.data[s.data.length - 1];
    svg += `<circle cx="${sx(last.x)}" cy="${sy(last.y)}" r="3" fill="${s.color}"/>`;
  }
  svg += `<text x="${W - P}" y="16" text-anchor="end" class="tooltip">` +
         series.map(s => `<tspan fill="${s.color}">■ ${esc(s.name)}</tspan>`).join("  ") +
         `</text></svg>`;
  el.innerHTML = svg;
}

function barChart(el, items, opts = {}) {
  const W = opts.width || 900, rowH = 26, P = 110;
  const H = items.length * rowH + 20;
  const maxV = Math.max(...items.map(d => d.value), 0.001);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  items.forEach((d, i) => {
    const y = i * rowH + 14, w = (W - P - 90) * d.value / maxV;
    svg += `<text x="${P - 8}" y="${y + 4}" text-anchor="end" class="tooltip">${esc(d.label)}</text>`;
    svg += `<rect x="${P}" y="${y - 9}" width="${Math.max(1, w)}" height="14" rx="3" fill="${d.color}"/>`;
    svg += `<text x="${P + w + 6}" y="${y + 4}" class="tooltip">${d.text}</text>`;
  });
  el.innerHTML = svg + "</svg>";
}

/* ------------------------------------------------------------ 渲染 */

function renderCaches() {
  const el = $("#cachePanel");
  if (!state.caches.length) { el.innerHTML = '<p class="muted">缓存尚未创建</p>'; return; }
  el.innerHTML = state.caches.map(c => {
    const ratio = c.logical_full_bytes ? c.train_bytes / c.logical_full_bytes : null;
    const kLabel = (c.top_k === 0 || c.top_k === c.n_classes)
      ? "完整输出 (K=全部)" : `top-${c.top_k} 类别`;
    return `<div class="cache-tile">
      <h4><span class="badge">${esc(c.tag)}</span> ${kLabel}</h4>
      <div class="progress ${c.finished ? "done" : ""}"><div style="width:${(c.fraction * 100).toFixed(1)}%"></div></div>
      <div class="kv">
        进度: <b>${c.done}/${c.total}</b> (${pct(c.fraction)})
        ${c.finished ? '<span class="badge ok">已完成</span>' : '<span class="badge warn">计算中, 学生可先用已就绪部分</span>'}<br>
        训练软标签: <b>${fmtBytes(c.train_bytes)}</b> · 验证输出: ${fmtBytes(c.val_bytes)}<br>
        分片数: ${c.shards} · 总占用: ${fmtBytes(c.bytes)}<br>
        等效完整训练缓存: ${fmtBytes(c.logical_full_bytes)}
        ${ratio != null ? `· 压缩比 <b>${ratio.toFixed(3)}</b>` : ""}
      </div></div>`;
  }).join("");
}

function renderRunPicker() {
  const sel = $("#runSelect");
  const cur = sel.value;
  sel.innerHTML = state.runs.map(r =>
    `<option value="${esc(r.name)}">${esc(r.name)}${r.summary ? " ✓" : " …"}</option>`).join("");
  if ([...sel.options].some(o => o.value === cur)) sel.value = cur;
}

function renderLoss() {
  const steps = events.filter(e => e.event === "train_step");
  const enabled = new Set([...document.querySelectorAll('[data-series]')]
    .filter(c => c.checked).map(c => c.dataset.series));
  const series = [
    { key: "loss", name: "总损失", color: COLORS.loss },
    { key: "soft_loss", name: "软标签(老师)", color: COLORS.soft_loss },
    { key: "hard_loss", name: "硬标签(真实)", color: COLORS.hard_loss },
  ].filter(s => enabled.has(s.key))
   .map(s => ({ name: s.name, color: s.color,
                data: steps.map(e => ({ x: e.step, y: e[s.key] })) }));
  lineChart($("#lossChart"), series, { xLabel: "训练步 step" });

  const tseries = [
    { name: "读缓存耗时(s)", color: COLORS.read,
      data: steps.map(e => ({ x: e.step, y: e.read_cache_s })) },
    { name: "前向+反向+更新(s)", color: COLORS.compute,
      data: steps.map(e => ({ x: e.step, y: e.compute_s })) },
  ];
  lineChart($("#timeChart"), tseries, { xLabel: "训练步 step", height: 200 });
  if (steps.length) {
    const avg = (k) => steps.reduce((a, e) => a + e[k], 0) / steps.length;
    $("#timeStats").textContent =
      `平均每步: 读缓存 ${(avg("read_cache_s") * 1000).toFixed(2)} ms · ` +
      `计算 ${(avg("compute_s") * 1000).toFixed(2)} ms · ` +
      `缓存读取占比 ${pct(avg("read_cache_s") / (avg("read_cache_s") + avg("compute_s")))}`;
  }
}

function renderValidation() {
  const vals = events.filter(e => e.event === "validation");
  if (!vals.length) { $("#valTable").innerHTML = '<p class="muted">暂无验证结果</p>'; return; }
  const series = [
    { name: "学生验证准确率", color: "#2563eb",
      data: vals.map(e => ({ x: e.epoch, y: e.student_val_acc })) },
    { name: "老师验证准确率", color: "#16a34a",
      data: vals.map(e => ({ x: e.epoch, y: e.teacher_val_acc })) },
  ];
  lineChart($("#valChart"), series, { xLabel: "epoch", height: 200 });

  // 不同 run(不同 top-K) 的最终准确率横向对比
  const items = state.runs.filter(r => r.summary).map(r => ({
    label: r.name,
    value: r.summary.student_val_acc,
    text: r.summary.student_val_acc.toFixed(4),
    color: r.name.includes("full") ? "#16a34a" : "#2563eb",
  }));
  const teacherAcc = state.runs.find(r => r.summary)?.summary.teacher_val_acc;
  if (teacherAcc != null) {
    items.unshift({ label: "teacher(老师)", value: teacherAcc,
                    text: teacherAcc.toFixed(4), color: "#6b7280" });
  }
  barChart($("#valTable"), items);
}

function renderClasses() {
  const run = $("#runSelect").value;
  getJSON(`/api/classes?run=${encodeURIComponent(run)}`).then(rep => {
    if (!rep.classes) { $("#classPanel").innerHTML = '<p class="muted">老师验证缓存尚未生成</p>'; return; }
    const thr = rep.weak_class_threshold;
    const rows = rep.classes.map(c => {
      const weak = c.teacher_recall != null && c.teacher_recall < thr;
      const bad = c.gap != null && c.gap > 0.08;
      const good = c.gap != null && c.gap <= 0.02;
      return `<tr class="${weak ? "weak" : ""} ${bad ? "bad" : good ? "good" : ""}">
        <td>${c.cls} ${esc(c.name)} ${weak ? '<span class="badge warn">老师弱类</span>' : ""}</td>
        <td>${c.teacher_recall == null ? "-" : c.teacher_recall.toFixed(3)}</td>
        <td>${c.student_recall == null ? "-" : c.student_recall.toFixed(3)}</td>
        <td>${c.gap == null ? "-" : c.gap.toFixed(3)}</td><td>${c.n_samples}</td></tr>`;
    }).join("");
    $("#classPanel").innerHTML =
      `<p class="muted">弱类(老师召回 &lt; ${thr})训练时软标签权重自动降为 ${rep.weak_class_weight} (需求7);
       差距列 = 老师召回 - 学生召回, 红色为学生学得最差的类别 (需求8)</p>
       <table><thead><tr><th>类别</th><th>老师召回</th><th>学生召回</th><th>差距</th><th>样本数</th></tr></thead>
       <tbody>${rows}</tbody></table>`;
  }).catch(e => $("#classPanel").innerHTML = `<p class="muted">${esc(e.message)}</p>`);
}

/* ------------------------------------------------------------ 样本抽查 */

function probBars(title, p, trueLabel) {
  if (!p) return "";
  const top = [...p.probs.map((v, i) => ({ v, i }))].sort((a, b) => b.v - a.v).slice(0, 5);
  const rows = top.map(d => {
    const cls = state.classNames[d.i];
    const isTrue = d.i === trueLabel, isPred = d.i === p.pred;
    const cls2 = isTrue && isPred ? "both" : isTrue ? "true" : isPred ? "pred" : "";
    return `<div class="bar-row"><span>${d.i} ${esc(cls)}</span>
      <div class="bar ${cls2}"><div style="width:${(d.v * 100).toFixed(1)}%"></div></div>
      <span>${d.v.toFixed(4)}</span></div>`;
  }).join("");
  return `<div class="sample-col"><h4>${esc(title)}
    <span class="badge ${p.correct ? "ok" : "warn"}">${p.correct ? "预测正确" : "预测错误"}</span></h4>${rows}</div>`;
}

async function inspectSample() {
  const kind = $("#sampleKind").value;
  const i = parseInt($("#sampleI").value, 10) || 0;
  const run = $("#runSelect").value;
  let rep;
  if (kind === "aug") {
    const a = parseInt($("#sampleA").value, 10) || 0;
    rep = await getJSON(`/api/sample/aug?i=${i}&a=${a}`);
  } else {
    rep = await getJSON(`/api/sample/val?i=${i}&run=${encodeURIComponent(run)}`);
  }
  const cols = Object.keys(rep).filter(k => k.startsWith("teacher_"))
    .map(k => probBars(`老师输出 (${k.replace("teacher_", "K=")})`, rep[k], rep.label));
  if (rep.student) cols.push(probBars("学生输出", rep.student, rep.label));
  $("#samplePanel").innerHTML =
    `<div class="sample-col"><h4>样本信息</h4>
      <div class="kv">真实标签: <span class="true-label">${rep.label} ${esc(rep.label_name)}</span><br>
      ${rep.kind === "aug" ? `增强份 a=${rep.a} · 缓存位置 pos=${rep.position}<br>
        <span class="muted">老师缓存按增强样本逐条存储, 软标签与该增强版本严格对应 (需求3)</span>`
        : "来自验证集"}</div></div>` + cols.join("");
}

/* ------------------------------------------------------------ 主循环 */

async function refresh() {
  try {
    state = await getJSON("/api/state");
    renderCaches();
    renderRunPicker();
    const run = $("#runSelect").value;
    if (run) {
      events = (await getJSON(`/api/run?name=${encodeURIComponent(run)}`)).events;
      renderLoss();
      renderValidation();
    }
    renderClasses();
    $("#lastUpdate").textContent = "更新于 " + new Date().toLocaleTimeString();
  } catch (e) {
    $("#lastUpdate").textContent = "刷新失败: " + e.message;
  }
}

document.addEventListener("change", (e) => {
  if (e.target.id === "runSelect" || e.target.dataset.series) refresh();
  if (e.target.id === "sampleKind") {
    $("#augALabel").style.display = e.target.value === "aug" ? "" : "none";
  }
});
$("#sampleBtn").addEventListener("click", inspectSample);
$("#sampleRandom").addEventListener("click", () => {
  const n = state.config ? ($("#sampleKind").value === "aug" ? state.config.n_train : state.config.n_val) : 100;
  $("#sampleI").value = Math.floor(Math.random() * n);
  $("#sampleA").value = Math.floor(Math.random() * (state.config?.n_aug || 1));
  inspectSample();
});
$("#sampleI").addEventListener("keydown", e => e.key === "Enter" && inspectSample());

setInterval(() => { if ($("#autoRefresh").checked) refresh(); }, 2000);
refresh();
