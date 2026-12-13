// envsim RF schematic: block-diagram symbols, signal-flow layout with folding, orthogonal wiring.
// Exposes window.RFSchem = {render, symbolFor, summary}.
(function () {
"use strict";

// ------------------------------------------------------------ path helpers (cell ~60 x 52 around 0,0)
const W = (x, y) => `M${x - 6},${y} c2,-5 4,-5 6,0 s4,5 6,0`;          // one sine period
const R = (x, y, w, h) => `M${x},${y} h${w} v${h} h${-w} Z`;
const C = r => `M${-r},0 a${r},${r} 0 1 0 ${2 * r},0 a${r},${r} 0 1 0 ${-2 * r},0`;
const SL = {top: "M-4,-5 L4,-13", mid: "M-4,4 L4,-4", bot: "M-4,13 L4,5"};  // stop-band slashes
const LR = {in: [[-30, 0], [-18, 0]], out: [[30, 0], [18, 0]]};

function filter(kind) {
  const b = [R(-18, -18, 36, 36), W(0, -9), W(0, 0), W(0, 9)];
  if (kind === "lowpass") b.push(SL.top);
  else if (kind === "highpass") b.push(SL.bot);
  else b.push(SL.top, SL.bot);
  return b;
}

// N-port box (touchstone, unknown custom blocks): ports alternate left / right.
function nport(ports, label) {
  const left = ports.filter((_, i) => i % 2 === 0), right = ports.filter((_, i) => i % 2 === 1);
  const n = Math.max(left.length, right.length, 1), h = Math.max(32, 16 * n + 8), y0 = -h / 2;
  const P = {};
  const place = (list, side) => list.forEach((p, i) => {
    const y = Math.round(y0 + (i + 0.5) * h / list.length);
    P[p] = [[30 * side, y], [18 * side, y]];
  });
  place(left, -1); place(right, 1);
  return {body: [R(-18, y0, 36, h)], ports: P, text: label ? {s: label, x: 0, y: 0} : null, h};
}

// AC port number tag ("P1") of source / termination blocks
const portTag = (p, x, y) => p.port !== null && p.port !== undefined && p.port !== "" ? {s: "P" + p.port, x, y, small: true} : null;

// Built-in symbols, functions of the block parameters (defaults merged in).
const BUILTIN = {
  source: p => ({body: [C(16), W(0, 0)], ports: {out: [[30, 0], [16, 0]]}, text: portTag(p, 0, -23)}),
  amplifier: () => ({body: ["M-18,-18 L20,0 L-18,18 Z"], ports: {in: [[-30, 0], [-18, 0]], out: [[30, 0], [20, 0]]}}),
  bb_gain: () => ({body: ["M-14,-14 L16,0 L-14,14 Z"], ports: {in: [[-30, 0], [-14, 0]], out: [[30, 0], [16, 0]]}}),
  mixer: p => ({
    body: [C(16), "M-11,-11 L11,11 M-11,11 L11,-11"],
    ports: {rf: [[-30, 0], [-16, 0]], if: [[30, 0], [16, 0]], lo: [[0, -30], [0, -16]]},
    text: p.iq ? {s: "IQ", x: 19, y: 17, small: true} : null}),
  splitter: () => ({
    body: [R(-18, -18, 36, 36), "M-18,0 L-6,0 L6,-10 L18,-10 M-6,0 L6,10 L18,10"],
    ports: {sum: [[-30, 0], [-18, 0]], a: [[30, -10], [18, -10]], b: [[30, 10], [18, 10]]}}),
  circulator: () => ({
    body: [C(16), "M-8,-5 A9,9 0 1 1 -4,8", "M-9,3 L-4,8 L1,4"],
    ports: {p1: [[-30, 0], [-16, 0]], p2: [[30, 0], [16, 0]], p3: [[0, 30], [0, 16]]}}),
  coupler: () => ({
    body: [R(-20, -14, 40, 28), "M-20,-6 L20,-6", "M-12,14 L-12,5 L12,5 L12,14"],
    ports: {in: [[-30, -6], [-20, -6]], thru: [[30, -6], [20, -6]], cpl: [[-12, 30], [-12, 14]], iso: [[12, 30], [12, 14]]}}),
  bandpass: () => ({body: filter("bandpass"), ports: LR}),
  if_filter: p => ({body: filter(p.kind || "lowpass"), ports: LR}),
  attenuator: () => ({body: [R(-18, -12, 36, 24), "M-13,0 L-9,-5 L-4,5 L0,-5 L4,5 L9,-5 L13,0"], ports: LR}),
  termination: p => ({
    body: ["M-14,0 L-11,-5 L-6,5 L-1,-5 L4,5 L6,0 L12,0 L12,10", "M4,10 L20,10 M7,14 L17,14 M10,18 L14,18"],
    ports: {p: [[-30, 0], [-14, 0]]}, text: portTag(p, 3, -13)}),
  mismatch: () => ({body: [R(-14, -14, 28, 28)], ports: {p1: [[-30, 0], [-14, 0]], p2: [[30, 0], [14, 0]]}, text: {s: "Γ", x: 0, y: 0}}),
  delay_line: () => ({
    body: ["M-14,-8 L14,-8 M-14,8 L14,8", "M-14,-8 a4,8 0 1 0 0,16 a4,8 0 1 0 0,-16", "M14,-8 a4,8 0 0 1 0,16"],
    ports: {in: [[-30, 0], [-18, 0]], out: [[30, 0], [18, 0]]}}),
  // record point: thru line through a box with a "rec" dot; arrow shows the forward direction
  record: p => ({
    body: [R(-16, -13, 32, 26), "M-16,0 L-9,0 M9,0 L16,0", "M3,9 L9,9 M6,6 L9,9 L6,12"],
    fill: [C(4.5)],
    ports: {in: [[-30, 0], [-16, 0]], out: [[30, 0], [16, 0]]},
    text: {s: "REC", x: 0, y: -21, small: true}}),
  radar_channel: () => ({
    body: ["M-14,12 L-14,-6 M-21,-14 L-14,-6 L-7,-14", "M14,12 L14,-6 M7,-14 L14,-6 L21,-14"],
    fill: ["M0,-25 L4,-21 L0,-17 L-4,-21 Z"], dashed: ["M-9,-14 L-5,-19 M9,-14 L5,-19"],
    ports: {tx: [[-30, 12], [-14, 12]], rx: [[30, 12], [14, 12]]}}),
};

function params(b, T) {
  const p = {};
  (T?.params || []).forEach(d => p[d.name] = d.default);
  return Object.assign(p, b.params || {});
}

// Symbol for a block: catalog-provided SYMBOL > built-in > generic N-port box.
function symbolFor(b, T, ports) {
  let s = null;
  if (T?.symbol) s = T.symbol;
  else if (b.type === "touchstone") s = nport(ports, "S");
  else if (BUILTIN[b.type]) s = BUILTIN[b.type](params(b, T));
  if (!s || !ports.every(p => s.ports && s.ports[p])) s = nport(ports, null);
  return s;
}

// ------------------------------------------------------------ parameter summary under the symbol
const eng = (v, u) => {
  if (v === null || v === undefined || !isFinite(v)) return "";
  const a = Math.abs(v), P = [[1e12, "T"], [1e9, "G"], [1e6, "M"], [1e3, "k"], [1, ""], [1e-3, "m"], [1e-6, "µ"], [1e-9, "n"], [1e-12, "p"], [1e-15, "f"]];
  for (const [f, s] of P) if (a >= f || f === 1e-15) return `${+(v / f).toPrecision(3)} ${s}${u}`;
};
const n1 = v => (v === null || v === undefined) ? "?" : +(+v).toPrecision(3);
let Z0 = 50;  // reference impedance for the "matched" text (sim.z0), set by render()

// impedance summary of source / termination: z_mode gamma | z | rlc_series | rlc_parallel | open | short
const absent = v => v === null || v === undefined || v === "" || (typeof v === "string" && /inf/i.test(v)) || !isFinite(+v);
const engN = v => eng(v, "").replace(" ", "");
function zsum(p) {
  const m = p.z_mode || "gamma";
  if (m === "open" || m === "short") return m;
  if (m === "z") {
    const r = absent(p.r) ? 0 : +p.r, x = absent(p.x) ? 0 : +p.x;
    return x ? `${engN(r)}${x < 0 ? "−" : "+"}j${engN(Math.abs(x))} Ω` : eng(r, "Ω");
  }
  if (m === "rlc_series" || m === "rlc_parallel") {
    const par = m === "rlc_parallel", e = [];
    if (!absent(p.r) && (par || +p.r !== 0)) e.push(eng(+p.r, "Ω"));
    if (!absent(p.l)) e.push(eng(+p.l, "H"));
    if (!absent(p.c)) e.push(eng(+p.c, "F"));
    return e.length ? e.join(par ? "‖" : "+") : (par ? "open" : "short");
  }
  return +p.gamma_mag ? `Γ ${n1(p.gamma_mag)}∠${n1(p.gamma_phase_deg || 0)}°` : `${n1(Z0)} Ω`;
}

function summary(b, T) {
  const p = params(b, T);
  switch (b.type) {
    case "source": { const z = zsum(p);
      return (p.waveform === "off" ? "off" : `${n1(p.power_dbm)} dBm ${p.waveform}` + ((p.phase_noise || []).length ? " · PN" : "")) + (z !== `${n1(Z0)} Ω` ? " · " + z : ""); }
    case "amplifier": return `G ${n1(p.gain_db)} dB` + (p.nf_db > 0 ? ` · NF ${n1(p.nf_db)}` : "") + (p.model !== "linear" ? ` · P1dB ${n1(p.p1db_out_dbm)}` : "");
    case "bb_gain": return `G ${n1(p.gain_db)} dB`;
    case "mixer": return `${p.iq ? "IQ" : "real"} · ${n1(p.conv_gain_db)} dB`;
    case "if_filter": return p.kind === "bandpass" ? `BP ${eng(p.f1, "Hz")}–${eng(p.f2, "Hz")}` : `${p.kind === "highpass" ? "HP" : "LP"} ${eng(p.f1, "Hz")}`;
    case "bandpass": return `${eng(p.f_center, "Hz")} · BW ${eng(p.bandwidth, "Hz")}`;
    case "attenuator": return `${n1(p.loss_db)} dB`;
    case "delay_line": return `τ ${eng(p.tau, "s")}`;
    case "mismatch": return `|Γ| ${n1(p.gamma_mag)}`;
    case "termination": return zsum(p);
    case "splitter": return "3 dB";
    case "circulator": return `iso ${n1(p.isolation_db)} dB`;
    case "coupler": return `${n1(p.coupling_db)} dB`;
    case "radar_channel": { const n = (p.targets || []).length; return `${n} target${n === 1 ? "" : "s"}`; }
    case "record": return (p.label ? p.label + " · " : "") + (p.quantity === "voltage" ? "V" : ({forward: "fwd", reverse: "rev", both: "fwd+rev"}[p.waves] || "fwd"));
    case "touchstone": return p.path ? String(p.path).split(/[\\/]/).pop() : `${p.n_ports_file || 2}-port`;
    default: return b.type;
  }
}

// ------------------------------------------------------------ layout
const OUT = new Set(["out", "if", "a", "b", "thru", "cpl", "iso", "rx", "p2", "p3"]);
const IN = new Set(["in", "rf", "lo", "sum", "tx", "p1", "p"]);
const CW = 150, CH = 118, PAD_X = 70, PAD_TOP = 58, ROW_GAP = 56;

function layout(net, types, portsOf, width, fold) {
  const B = net.blocks, idx = {}; B.forEach((b, i) => idx[b.id] = i);
  const edges = [], und = B.map(() => []);
  net.connections.forEach(([p, q]) => {
    const [a, pa] = p.split("."), [c, pc] = q.split(".");
    const i = idx[a], j = idx[c]; if (i === undefined || j === undefined || i === j) return;
    und[i].push(j); und[j].push(i);
    if (IN.has(pa) && OUT.has(pc)) edges.push([j, i]); else edges.push([i, j]);
  });
  // longest-path layering (bounded, so feedback loops cannot run away)
  const L = B.map(() => 0);
  for (let it = 0; it < B.length; it++) {
    let ch = false;
    edges.forEach(([u, v]) => { if (L[v] < L[u] + 1 && L[u] + 1 < B.length) { L[v] = L[u] + 1; ch = true; } });
    if (!ch) break;
  }
  // order inside a layer by mean position of neighbours in earlier layers
  const layers = []; B.forEach((b, i) => (layers[L[i]] = layers[L[i]] || []).push(i));
  const ord = B.map(() => 0);
  layers.forEach(list => {
    if (!list) return;
    list.forEach(i => { const nb = und[i].filter(j => L[j] < L[i]); ord[i] = nb.length ? nb.reduce((s, j) => s + ord[j], 0) / nb.length : 0; });
    list.sort((a, b) => ord[a] - ord[b]); list.forEach((i, k) => ord[i] = ord[i] + k * 1e-3);
  });
  const nL = layers.length;
  const cpr = fold ? Math.max(3, Math.floor((width - 2 * PAD_X + CW) / CW)) : Math.max(1, nL);
  const nRows = Math.ceil(nL / cpr);
  const pos = {};
  let y0 = PAD_TOP, maxCol = 0;
  for (let r = 0; r < nRows; r++) {
    let stack = 1;
    for (let c = 0; c < cpr; c++) stack = Math.max(stack, (layers[r * cpr + c] || []).length);
    for (let c = 0; c < cpr; c++) {
      const li = r * cpr + c; if (li >= nL) break;
      const mir = r % 2 === 1, col = mir ? cpr - 1 - c : c; maxCol = Math.max(maxCol, col);
      (layers[li] || []).forEach((i, k) => pos[i] = {x: PAD_X + col * CW, y: y0 + k * CH, m: mir, row: r});
    }
    y0 += stack * CH + ROW_GAP;
  }
  return {pos, width: PAD_X * 2 + maxCol * CW + 20, height: y0 - ROW_GAP + 30};
}

// ------------------------------------------------------------ wiring
function route(A, dA, B, dB, topA, topB) {
  // horizontal stubs clear the port-name labels before a wire may turn
  const st = d => d[0] !== 0 ? 24 : 12;
  const p1 = [A[0] + dA[0] * st(dA), A[1] + dA[1] * st(dA)], p2 = [B[0] + dB[0] * st(dB), B[1] + dB[1] * st(dB)];
  const pts = [A, p1];
  const hA = dA[0] !== 0, hB = dB[0] !== 0;
  if (hA && hB) {
    if (dA[0] === -dB[0] && (p2[0] - p1[0]) * dA[0] >= 0) {              // facing each other: Z
      const mx = (p1[0] + p2[0]) / 2; pts.push([mx, p1[1]], [mx, p2[1]]);
    } else if (dA[0] === dB[0]) {                                          // same side: C
      const X = dA[0] > 0 ? Math.max(p1[0], p2[0]) : Math.min(p1[0], p2[0]); pts.push([X, p1[1]], [X, p2[1]]);
    } else {                                                               // backwards: go over the top
      const ty = Math.abs(p1[1] - p2[1]) > 70 ? (p1[1] + p2[1]) / 2 : Math.min(topA, topB) - 22;
      pts.push([p1[0], ty], [p2[0], ty]);
    }
  } else if (hA && !hB) pts.push([p1[0], p2[1]]);
  else if (!hA && hB) pts.push([p1[0], p2[1]]);
  else { const my = (p1[1] + p2[1]) / 2; pts.push([p1[0], my], [p2[0], my]); }
  pts.push(p2, B);
  const clean = pts.filter((p, i) => i === 0 || p[0] !== pts[i - 1][0] || p[1] !== pts[i - 1][1]);
  return "M" + clean.map(p => `${Math.round(p[0] * 10) / 10},${Math.round(p[1] * 10) / 10}`).join(" L");
}

const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

// ------------------------------------------------------------ render
// opts: {types, portsOf, colors, width, fold, showPorts, showParams, selected}
function render(net, o) {
  const B = net.blocks;
  Z0 = +(net.sim && net.sim.z0) || 50;
  if (!B.length) return `<div style="padding:24px;color:var(--mute)">Add blocks to see the schematic.</div>`;
  const {pos, width, height} = layout(net, o.types, o.portsOf, o.width, o.fold);
  const used = new Set(net.connections.flat());
  const P = {}, syms = {};
  B.forEach((b, i) => {
    const T = o.types[b.type], ports = o.portsOf(b), s = symbolFor(b, T, ports), q = pos[i], f = q.m ? -1 : 1;
    syms[i] = s;
    ports.forEach(pn => {
      const [out, inn] = s.ports[pn], dx = out[0] - inn[0], dy = out[1] - inn[1];
      const d = Math.abs(dx) >= Math.abs(dy) ? [Math.sign(dx) * f, 0] : [0, Math.sign(dy)];
      P[b.id + "." + pn] = {xy: [q.x + f * out[0], q.y + out[1]], d, top: q.y - (s.h ? s.h / 2 : 30)};
    });
  });
  let svg = `<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg" class="rfschem">`;
  svg += `<defs><marker id="rfar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M2 1L8 5L2 9" fill="none" stroke="var(--mute)" stroke-width="1.5"/></marker></defs>`;
  net.connections.forEach(([a, c]) => {
    const A = P[a], Cc = P[c]; if (!A || !Cc) return;
    const d = route(A.xy, A.d, Cc.xy, Cc.d, A.top, Cc.top);
    // halo first: a later wire cuts a small gap into earlier ones, so crossings never read as junctions
    svg += `<path class="halo" d="${d}"/><path class="wire" d="${d}"><title>${esc(a)} ↔ ${esc(c)}</title></path>`;
  });
  B.forEach((b, i) => {
    const T = o.types[b.type], s = syms[i], q = pos[i], f = q.m ? -1 : 1;
    const col = o.colors[T?.category] || "var(--mute)", sel = o.selected === b.id;
    const st = sel ? "var(--acc)" : "var(--text)";
    let g = `<g class="blk${sel ? " sel" : ""}" data-id="${esc(b.id)}"><title>${esc(b.id)} · ${esc(b.type)}${T?.description ? "\n" + esc(T.description) : ""}</title>`;
    const hh = s.h ? s.h / 2 + 4 : 31;
    g += `<rect x="${q.x - 36}" y="${q.y - hh}" width="72" height="${2 * hh}" fill="transparent" stroke="none" class="hit"/>`;
    g += `<g transform="translate(${q.x},${q.y}) scale(${f},1)" fill="none" stroke="${st}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round">`;
    (s.body || []).forEach(d => g += `<path d="${d}"/>`);
    (s.fill || []).forEach(d => g += `<path d="${d}" fill="${st}"/>`);
    (s.dashed || []).forEach(d => g += `<path d="${d}" stroke-dasharray="2 2" stroke-width="1.2"/>`);
    Object.values(s.ports).forEach(([out, inn]) => g += `<path d="M${out[0]},${out[1]} L${inn[0]},${inn[1]}"/>`);
    g += `</g>`;
    if (s.text) g += `<text x="${q.x + f * s.text.x}" y="${q.y + s.text.y}" text-anchor="middle" dominant-baseline="central" style="fill:${st};font-size:${s.text.small ? 9.5 : 14}px;font-weight:600">${esc(s.text.s)}</text>`;
    o.portsOf(b).forEach(pn => {
      const pp = P[b.id + "." + pn], [x, y] = pp.xy, sink = b.type === "record" && pn === "out",
        free = !used.has(b.id + "." + pn) && !sink, open = sink && !used.has(b.id + "." + pn);
      g += `<circle cx="${x}" cy="${y}" r="2.8" fill="var(--panel)" stroke="${free ? "var(--warn)" : st}" stroke-width="1.1"${free ? ' stroke-dasharray="1.5 1.2"' : ""}><title>${esc(b.id + "." + pn)}${free ? " (unconnected → Z0)" : open ? " (open: ends into matched Z0)" : ""}</title></circle>`;
      if (o.showPorts) {
        const [dx, dy] = pp.d;
        const tx = dx > 0 ? x + 5 : dx < 0 ? x - 5 : x + 5, ty = dy > 0 ? y + 4 : dy < 0 ? y - 5 : y - 5;
        g += `<text x="${tx}" y="${ty}" text-anchor="${dx < 0 ? "end" : "start"}" style="fill:var(--mute);font-size:9.5px">${esc(pn)}</text>`;
      }
    });
    // label below the symbol, or above it when wires leave through the bottom edge
    const ys = Object.values(s.ports).map(([out]) => out[1]);
    const below = Math.max(...ys) < 28 || Math.min(...ys) <= -28;
    const ext = below ? Math.max(Math.max(...ys), s.h ? s.h / 2 : 22, 22) : Math.max(-Math.min(...ys), s.h ? s.h / 2 : 18, 18);
    const ly = below ? q.y + ext + 16 : q.y - ext - (o.showParams ? 26 : 12), tw = b.id.length * 6.8;
    g += `<circle cx="${q.x - tw / 2 - 7}" cy="${ly - 4}" r="3.5" fill="${col}"/>`;
    g += `<text x="${q.x}" y="${ly}" text-anchor="middle" style="font-weight:600;font-size:12px${sel ? ";fill:var(--acc)" : ""}">${esc(b.id)}</text>`;
    if (o.showParams) g += `<text x="${q.x}" y="${ly + 14}" text-anchor="middle" style="fill:var(--mute);font-size:10.5px">${esc(summary(b, T))}</text>`;
    svg += g + `</g>`;
  });
  return svg + "</svg>";
}

window.RFSchem = {render, symbolFor, summary, zsum, BUILTIN};
})();
