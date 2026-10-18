// Build the DINO-WM PushT results deck from results_table.json (see DINO_WM_RESULTS_SLIDE_PLAN.md).
//   python3 build_results_table.py && NODE_PATH=<dir with pptxgenjs> PPTX_SKILL=<pptx skill dir> node build_deck.js
// Metrics that have not been collected are drawn as dashed "pending" frames, never estimated.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));
let applyTheme = async () => {};
const themeHelper = process.env.PPTX_SKILL && path.join(process.env.PPTX_SKILL, "scripts", "apply_theme.js");
if (themeHelper && fs.existsSync(themeHelper)) ({ applyTheme } = require(themeHelper));

const OUT = process.env.DECK_OUT || path.join(__dirname, "DINO_WM_PushT_Results.pptx");
const T = JSON.parse(fs.readFileSync(path.join(__dirname, "results_table.json"), "utf8"));
const CFG = T.configurations;
const OK = CFG.filter((c) => c.status === "ok");
const get = (s, i) => CFG.find((c) => c.samples === s && c.iterations === i);
const REP = get(T.representative.samples, T.representative.iterations);
const SAMPLES = [100, 300, 600];
const ITERS = [5, 10, 30];
const META = T.metadata;

// ---------- formatting ----------
const f = (v, d = 1) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const range = (vals, d = 1, unit = "") => `${f(Math.min(...vals), d)}–${f(Math.max(...vals), d)}${unit}`;
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;
const cfgLabel = (c) => `${c.samples}×${c.iterations}`;

// ---------- theme ----------
const HEX = {
  ink: "1B2430", slate: "4A5866", muted: "6B7A89", rule: "C9D1D9", grid: "E3E7EB", wash: "EEF1F4", pendFill: "F6F7F9", pendLine: "9AA5B1",
  pre: "8C959F", dino: "2F6DB5", roll: "D9731F", cost: "7B4FA8", cem: "2E8B57",
  ink3: ["B8C2CC", "6B7A89", "1B2430"], white: "FFFFFF", darkText: "CBD3DC",
};
const THEME = {
  name: "DINO-WM Hardware",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.ink, lt1: "FFFFFF", dk2: HEX.slate, lt2: HEX.wash,
    accent1: HEX.dino, accent2: HEX.roll, accent3: HEX.cost, accent4: HEX.cem, accent5: HEX.pre, accent6: HEX.muted,
    hlink: HEX.dino, folHlink: HEX.cost,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.author = "Varun Pal";
pres.title = "DINO-WM PushT performance characterization";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const STAGE = { pre: C.accent5, dino: C.accent1, roll: C.accent2, cost: C.accent3, cem: C.accent4 };

const W = 13.333, M = 0.6, CW = W - 2 * M, TOP = 1.5;
const SRC_Y = 6.98;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.ink },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.55, w: CW, h: 1.5, fontSize: 44, bold: true, color: "FFFFFF", valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.2, w: CW, h: 0.9, fontSize: 22, color: HEX.darkText, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
const contentObjects = (dark) => [
  { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: CW, h: 0.95, fontSize: 28, bold: true, color: dark ? "FFFFFF" : HEX.ink, valign: "middle", align: "left", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "source", type: "body", x: M, y: SRC_Y, w: CW - 0.8, h: 0.32, fontSize: 10, color: dark ? HEX.darkText : HEX.muted, valign: "middle", margin: 0 }, text: "" } },
];
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: contentObjects(false),
  slideNumber: { x: W - M - 0.6, y: SRC_Y, w: 0.6, h: 0.32, fontSize: 10, color: HEX.muted, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT_DARK",
  background: { color: HEX.ink },
  objects: contentObjects(true),
  slideNumber: { x: W - M - 0.6, y: SRC_Y, w: 0.6, h: 0.32, fontSize: 10, color: HEX.darkText, align: "right" },
});

// ---------- helpers ----------
let section = "";
function newSlide(master, title, src, notes) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (src) s.addText(src, { placeholder: "source" });
  if (notes) s.addNotes(notes);
  return s;
}
function addSection(title) {
  section = title;
  pres.addSection({ title });
}
const SRC_SWEEP = `Source: Slurm array ${T.array_job_id} (${OK.length}/9 tasks complete) · reports/dino_wm/pusht/a100/2026-10-17/results_table.json`;

function text(s, t, o) {
  s.addText(t, { isTextBox: true, margin: 0, color: C.text1, fontSize: 14, valign: "top", ...o });
}
function pending(s, x, y, w, h, head, need, name) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: HEX.pendFill }, line: { color: HEX.pendLine, width: 1, dashType: "dash" }, objectName: name || "pending frame" });
  s.addText(
    [
      { text: "PENDING DATA", options: { bold: true, fontSize: 11, color: HEX.muted, charSpacing: 2, breakLine: true } },
      { text: head, options: { bold: true, fontSize: 16, color: HEX.ink, breakLine: true } },
      { text: need, options: { fontSize: 13, color: HEX.slate } },
    ],
    { x: x + 0.3, y: y + 0.2, w: w - 0.6, h: h - 0.4, isTextBox: true, margin: 0, valign: "middle", paraSpaceAfter: 6, objectName: (name || "pending") + " text" }
  );
}
function stat(s, x, y, w, big, label, opts = {}) {
  text(s, big, { x, y, w, h: 0.62, fontSize: opts.size || 36, bold: true, color: opts.color || C.text1, valign: "bottom" });
  text(s, label, { x, y: y + 0.68, w, h: opts.labelH || 0.75, fontSize: 13, color: opts.labelColor || C.text2 });
}
const AX = () => ({
  catAxisLabelColor: HEX.slate, valAxisLabelColor: HEX.slate, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineColor: HEX.rule, valAxisLineShow: false, showTitle: true, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.ink,
  showValAxisTitle: true, showCatAxisTitle: true, valAxisTitleFontSize: 12, catAxisTitleFontSize: 12, valAxisTitleColor: HEX.slate,
  catAxisTitleColor: HEX.slate, valAxisTitleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  dataLabelFontSize: 11, dataLabelColor: HEX.ink, legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.slate,
});
// Chart XML edits pptxgenjs cannot express, applied after writeFile, keyed by chart order.
const chartPost = [];
function addChart(s, type, data, opts, post) {
  s.addChart(type, data, opts);
  chartPost.push({ title: opts.title, post: post || {} });
}
function arrow(s, x1, y1, x2, y2, color, o = {}) {
  s.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1, line: { color, width: o.width || 1.5, endArrowType: o.noHead ? undefined : "triangle", dashType: o.dash },
  });
}
function cellFill(v, lo, hi) {
  // light wash -> ink, linear in value
  const a = [0xee, 0xf1, 0xf4], b = [0x1b, 0x24, 0x30];
  const t = hi > lo ? (v - lo) / (hi - lo) : 0;
  const c = a.map((x, k) => Math.round(x + (b[k] - x) * (0.12 + 0.88 * t)));
  return { fill: c.map((x) => x.toString(16).padStart(2, "0")).join("").toUpperCase(), dark: t > 0.45 };
}

const fit = T.fit;
const coldVals = OK.map((c) => c.cold_s);
const rep = REP.status === "ok";

// =============================== INTRODUCTION ===============================
addSection("Introduction");

// ---- 1. Title ----
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: section });
  s.addText("DINO-WM PushT performance characterization", { placeholder: "title" });
  s.addText("Where observation-to-action latency, memory, and energy go on an NVIDIA A100", { placeholder: "body" });
  text(s, `Varun Pal · CS 598 HSAI · October 2026`, { x: M, y: 4.15, w: 8, h: 0.4, fontSize: 16, color: HEX.darkText });
  // execution strip
  const y = 5.55, h = 0.55;
  const parts = [
    { t: "observation + goal", w: 1.75, outline: true },
    { t: "preprocess", w: 1.3, c: STAGE.pre },
    { t: "DINO encode", w: 1.4, c: STAGE.dino },
    { t: "rollout", w: 1.35, c: STAGE.roll, join: true },
    { t: "cost", w: 1.35, c: STAGE.cost, join: true },
    { t: "CEM update", w: 1.35, c: STAGE.cem },
    { t: "selected five-action chunk", w: 2.25, outline: true },
  ];
  let x = M;
  parts.forEach((p, k) => {
    if (p.outline) s.addShape(pres.shapes.RECTANGLE, { x, y, w: p.w, h, fill: { color: HEX.ink }, line: { color: HEX.darkText, width: 1 } });
    else s.addShape(pres.shapes.RECTANGLE, { x, y, w: p.w, h, fill: { color: p.c }, line: { color: p.c, width: 0.5 } });
    text(s, p.t, { x, y, w: p.w, h, align: "center", valign: "middle", fontSize: 13, bold: !p.outline, color: "FFFFFF" });
    x += p.w;
    if (!p.join && k < parts.length - 1) {
      arrow(s, x + 0.05, y + h / 2, x + 0.25, y + h / 2, HEX.darkText, { width: 1.25 });
      x += 0.3;
    }
  });
  const loopX0 = M + 1.75 + 0.3 + 1.3 + 0.3 + 1.4 + 0.3;
  text(s, "CEM loop × iterations", { x: loopX0, y: y - 0.38, w: 4.05, h: 0.3, fontSize: 12, color: HEX.darkText, align: "center" });
  text(s, "NVIDIA A100-SXM4 40 GB", { x: M, y: y + h + 0.15, w: 4, h: 0.3, fontSize: 12, color: HEX.darkText });
  text(s, "simulator excluded", { x: W - M - 4, y: y + h + 0.15, w: 4, h: 0.3, fontSize: 12, color: HEX.darkText, align: "right" });
  s.addNotes("Workload: DINO-WM PushT checkpoint, released CEM planner. Platform: one A100-SXM4-40GB on NCSA Delta. Measurement boundary: from simulator-shaped observation and goal arrays to the selected five-action chunk; the PushT simulator is outside every timed region.");
}

// ---- 2. Questions ----
{
  const s = newSlide("CONTENT", "Questions answered by the study", null,
    "Four measurable questions. Two have complete answers from the clean sweep with NVML power; stage, kernel, and per-stage energy questions need the instrumented runs that have not been executed yet.");
  const cx = W / 2, cy = 3.95;
  s.addShape(pres.shapes.LINE, { x: cx, y: 1.55, w: 0, h: 4.75, line: { color: HEX.rule, width: 0.75 } });
  s.addShape(pres.shapes.LINE, { x: M, y: cy, w: CW, h: 0, line: { color: HEX.rule, width: 0.75 } });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx - 1.15, y: cy - 0.42, w: 2.3, h: 0.84, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: HEX.rule, width: 0.75 } });
  text(s, "DINO-WM planner\non one A100", { x: cx - 1.15, y: cy - 0.42, w: 2.3, h: 0.84, align: "center", valign: "middle", fontSize: 13, bold: true });
  const Q = [
    ["1", "How long does one observation-to-action decision take?", "Median and p95 wall time, n=30; cold start reported separately", `Answered for ${OK.length} of 9 configurations · slides 5–6`, true],
    ["2", "Which planning stages contribute that time?", "CUDA-event time per NVTX-bracketed stage", "Per module answered (batch 1) · slide 8; planner stages pending · slide 7", true],
    ["3", "Which GPU kernels bound the dominant stages?", "Kernel time share, roofline position, stall reasons", "Pending Nsight Systems and Nsight Compute · slides 9–11", false],
    ["4", "How much energy does each decision cost?", "NVML-integrated GPU energy, total and above idle", `${OK.length}/9 configurations answered; per stage pending · slides 12–13`, true],
  ];
  const qw = cx - M - 1.5;
  Q.forEach(([n, q, metric, status, done], k) => {
    const x = k % 2 === 0 ? M : cx + 0.4;
    const y = k < 2 ? 1.55 : cy + 0.35;
    text(s, n, { x, y, w: 0.5, h: 0.6, fontSize: 32, bold: true, color: done ? C.text1 : HEX.pendLine });
    text(s, q, { x: x + 0.6, y, w: qw - 0.6 + (k % 2 === 0 ? 0 : 0.6), h: 1.02, fontSize: 20, bold: true });
    text(s, metric, { x: x + 0.6, y: y + 1.08, w: qw - 0.6, h: 0.48, fontSize: 14, color: C.text2 });
    text(s, status, { x: x + 0.6, y: y + 1.58, w: qw - 0.6, h: 0.42, fontSize: 13, bold: true, color: done ? HEX.cem : HEX.muted });
  });
  text(s, "Out of scope: planning quality and task success, and PushT simulator execution time.", { x: M, y: 6.45, w: CW, h: 0.35, fontSize: 13, italic: true, color: C.text2 });
}

// ---- 3. Execution path ----
{
  const s = newSlide("CONTENT", "Observation-to-action execution path",
    "Source: dino_wm planning/cem.py (CEMPlanner) and profiling/dino_wm/pusht/profile_dino_pusht_planner.py staged_plan(); stage colors are used throughout the deck",
    "One planning call. The goal is encoded once. Each CEM iteration samples N action sequences, rolls the world model forward for all N, scores them against the goal latent, keeps the top 30, and refits the Gaussian. Per the source, the rollout re-encodes the current observation with DINOv2 for all N copies every iteration, so per-iteration work is proportional to N.");
  const bw = 1.5, gap = (CW - 7 * bw) / 6, by = 2.25, bh = 1.0;
  const B = [
    ["Observation & goal preprocessing", STAGE.pre, "224×224 RGB + proprio; current observation and goal"],
    ["DINOv2 goal encoding", STAGE.dino, "ViT-S/14, frozen; once per call"],
    ["CEM sampling", STAGE.cem, "N Gaussian action sequences, shape N × 5 × 10"],
    ["World-model rollout", STAGE.roll, "re-encode N observation copies; predict 5 steps"],
    ["Cost + elite selection", STAGE.cost, "goal-latent distance; argsort → top 30"],
    ["Distribution update", STAGE.cem, "elite μ and σ; host .item() sync"],
    ["Selected action chunk", null, "μ → 1 × 5 × 10 tensor"],
  ];
  const bx = (k) => M + k * (bw + gap);
  // measurement boundary
  s.addShape(pres.shapes.RECTANGLE, { x: M - 0.12, y: 1.45, w: CW + 0.24, h: 3.9, fill: { type: "none" }, line: { color: HEX.slate, width: 1, dashType: "dash" }, objectName: "measurement boundary" });
  text(s, "Measurement boundary (CUDA-event timed region)", { x: W - M - 5, y: 1.52, w: 4.95, h: 0.3, fontSize: 12, color: C.text2, align: "right" });
  // CEM loop frame
  const lx = bx(2) - 0.1, lw = bx(5) + bw + 0.1 - lx;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: lx, y: 1.85, w: lw, h: 2.25, rectRadius: 0.1, fill: { color: "F7F8FA" }, line: { color: HEX.rule, width: 1 }, objectName: "CEM loop" });
  text(s, "CEM loop × iterations (5 · 10 · 30)", { x: lx + 0.12, y: 1.9, w: 4, h: 0.3, fontSize: 12, bold: true, color: C.text2 });
  B.forEach(([t, c, d], k) => {
    const x = bx(k);
    if (c) s.addShape(pres.shapes.RECTANGLE, { x, y: by, w: bw, h: bh, fill: { color: c }, line: { color: c, width: 0.5 }, objectName: t });
    else s.addShape(pres.shapes.RECTANGLE, { x, y: by, w: bw, h: bh, fill: { color: "FFFFFF" }, line: { color: HEX.cem, width: 1.5 }, objectName: t });
    text(s, t, { x: x + 0.06, y: by, w: bw - 0.12, h: bh, align: "center", valign: "middle", fontSize: 14, bold: true, color: c ? "FFFFFF" : HEX.cem });
    text(s, d, { x, y: 4.2, w: bw, h: 1.05, fontSize: 13, color: C.text2 });
    if (k < 6) arrow(s, x + bw + 0.03, by + bh / 2, x + bw + gap - 0.03, by + bh / 2, HEX.slate, { width: 1.25 });
  });
  // DINO re-encode marker inside rollout
  s.addShape(pres.shapes.RECTANGLE, { x: bx(3) + 0.15, y: by + bh - 0.06, w: bw - 0.3, h: 0.3, fill: { color: STAGE.dino }, line: { color: "FFFFFF", width: 1 } });
  text(s, "DINO ×N", { x: bx(3) + 0.15, y: by + bh - 0.06, w: bw - 0.3, h: 0.3, align: "center", valign: "middle", fontSize: 11, bold: true, color: "FFFFFF" });
  // return arrow
  const rx1 = bx(5) + bw / 2, rx0 = bx(2) + bw / 2, ry = 3.82;
  arrow(s, rx1, by + bh, rx1, ry, HEX.slate, { noHead: true, width: 1.25 });
  arrow(s, rx1, ry, rx0, ry, HEX.slate, { noHead: true, width: 1.25 });
  arrow(s, rx0, ry, rx0, by + bh + 0.02, HEX.slate, { width: 1.25 });
  text(s, "next iteration", { x: bx(4), y: ry - 0.3, w: bw, h: 0.26, align: "center", fontSize: 11, color: C.text2 });
  // simulator outside
  const sx = W / 2 - 1.9, sy = 5.7, sw = 3.8, sh = 0.62;
  s.addShape(pres.shapes.RECTANGLE, { x: sx, y: sy, w: sw, h: sh, fill: { color: HEX.pendFill }, line: { color: HEX.pendLine, width: 1, dashType: "dash" }, objectName: "simulator" });
  text(s, "PushT simulator (not measured)", { x: sx, y: sy, w: sw, h: sh, align: "center", valign: "middle", fontSize: 14, color: HEX.muted });
  const ax = bx(6) + bw / 2, ox = bx(0) + bw / 2, my = sy + sh / 2;
  arrow(s, ax, 5.35, ax, my, HEX.pendLine, { noHead: true, dash: "dash" });
  arrow(s, ax, my, sx + sw + 0.02, my, HEX.pendLine, { dash: "dash" });
  arrow(s, sx - 0.02, my, ox, my, HEX.pendLine, { noHead: true, dash: "dash" });
  arrow(s, ox, my, ox, 5.37, HEX.pendLine, { dash: "dash" });
  text(s, "CPU/GPU placement and host-device transfer sizes are left unannotated until the Nsight Systems trace confirms them.", { x: M, y: 6.5, w: CW, h: 0.4, fontSize: 12, italic: true, color: C.text2 });
}

// ---- 4. Experimental design ----
{
  const s = newSlide("CONTENT", "Experimental design and measurement layers",
    `Source: sacct for array ${T.array_job_id} · profiling/dino_wm/pusht/slurm/dino_pusht_sweep_array_a100.sbatch · elapsed = Slurm wall time per task (m:ss)`,
    "Nine CEM configurations, one Slurm task each, on a dedicated A100. Clean timing has no profiler hooks. The instrumented layers perturb timing, so their numbers are reported separately and never pooled with the clean statistics.");
  text(s, "CEM sweep: one Slurm task per cell", { x: M, y: TOP, w: 6.2, h: 0.35, fontSize: 16, bold: true });
  const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.slate, fill: { color: "FFFFFF" }, align: "center" } });
  const rows = [[hdr("samples \\ iterations"), ...ITERS.map((i) => hdr(String(i)))]];
  SAMPLES.forEach((sN) => {
    const r = [hdr(String(sN))];
    ITERS.forEach((i) => {
      const c = get(sN, i);
      const done = c.status === "ok";
      const state = done ? "complete" : c.slurm_state === "RUNNING" ? "running" : "queued";
      r.push({
        text: [
          { text: state, options: { bold: true, breakLine: true, color: done ? HEX.ink : HEX.muted } },
          { text: done ? mmss(c.slurm_elapsed_s) : "—", options: { color: done ? HEX.slate : HEX.muted } },
        ],
        options: { fill: { color: done ? HEX.wash : "FFFFFF" }, align: "center", valign: "middle" },
      });
    });
    rows.push(r);
  });
  s.addTable(rows, { x: M, y: TOP + 0.45, w: 6.2, colW: [1.7, 1.5, 1.5, 1.5], rowH: [0.5, 0.95, 0.95, 0.95], fontSize: 14, fontFace: "Calibri", color: HEX.ink, border: { type: "solid", pt: 0.75, color: HEX.rule }, valign: "middle" });
  text(s, [
    { text: "Fixed per cell: horizon 5, top-k 30, 2 warmup + 30 measured calls, 1× A100 40 GB, 8 CPU cores, 96 GB host RAM, FP32.", options: { breakLine: true } },
    { text: "Precision: FP32 tensors and the released model path; TF32 backend state was not recorded. Clean and instrumented runs are never pooled." },
  ], { x: M, y: 5.45, w: 6.2, h: 1.2, fontSize: 14, color: C.text2, paraSpaceAfter: 8 });

  const L = [
    ["Clean CUDA-event timing", "Planner call only; no profiler hooks", `collected · ${OK.length}/9`, true],
    ["Intrusive per-stage timing", "CUDA events + NVTX around each stage", "pending", false],
    ["Nsight Systems timeline", "CUDA, NVTX, OS runtime, cuBLAS/cuDNN", "pending", false],
    ["Nsight Compute kernel metrics", "Kernels covering ≥95% of GPU time", "pending", false],
    ["NVML power sampling", "nvidia-smi every 100 ms + 10 s idle windows", `collected · ${OK.length}/9`, true],
  ];
  const lx = 7.35, lw = W - M - lx;
  text(s, "Measurement stack", { x: lx, y: TOP, w: lw, h: 0.35, fontSize: 16, bold: true });
  L.forEach(([t, d, st, done], k) => {
    const y = TOP + 0.5 + k * 0.92;
    s.addShape(pres.shapes.OVAL, { x: lx, y: y + 0.1, w: 0.5, h: 0.5, fill: { color: done ? HEX.ink : "FFFFFF" }, line: { color: done ? HEX.ink : HEX.pendLine, width: 1, dashType: done ? "solid" : "dash" } });
    text(s, String(k + 1), { x: lx, y: y + 0.1, w: 0.5, h: 0.5, align: "center", valign: "middle", fontSize: 14, bold: true, color: done ? "FFFFFF" : HEX.muted });
    text(s, t, { x: lx + 0.7, y, w: lw - 2.4, h: 0.38, fontSize: 16, bold: true });
    text(s, d, { x: lx + 0.7, y: y + 0.4, w: lw - 2.4, h: 0.35, fontSize: 12, color: C.text2 });
    text(s, st, { x: W - M - 1.6, y: y + 0.1, w: 1.6, h: 0.5, fontSize: 13, bold: done, color: done ? HEX.cem : HEX.muted, align: "right", valign: "middle" });
  });
}

// ================================= RESULTS =================================
addSection("Results");

// ---- 5. Latency scaling ----
{
  const s = newSlide("CONTENT", `Latency scales at ${f(fit.ms_per_candidate_iteration, 2)} ms per candidate-iteration`, SRC_SWEEP,
    `Steady-state medians over n=30 calls; whiskers run from median to p95. Fit through the origin over all ${fit.n_points} completed configurations: latency = ${f(fit.ms_per_candidate_iteration, 2)} ms × samples × iterations, R² = ${f(fit.r2, 4)}, max deviation ${f(100 * fit.max_rel_dev, 1)}%. Cold first calls are excluded from the lines.`);
  const xs = ITERS;
  const series = SAMPLES.map((sN) => ({
    name: `${sN} samples`,
    values: xs.map((i) => { const c = get(sN, i); return c.status === "ok" ? +c.median_s.toFixed(3) : null; }),
  }));
  const err = SAMPLES.map((sN) => xs.map((i) => { const c = get(sN, i); return c.status === "ok" ? c.p95_s - c.median_s : 0; }));
  const lastIdx = series.map((se) => se.values.reduce((a, v, k) => (v !== null ? k : a), -1));
  const ymax = Math.max(...OK.map((c) => c.p95_s));
  addChart(s, pres.charts.SCATTER, [{ name: "iterations", values: xs }, ...series], {
    x: M, y: TOP, w: 8.4, h: 5.3, ...AX(), title: "Median planning latency per decision (whiskers: p95), n=30",
    chartColors: HEX.ink3, lineSize: 2.25, lineDataSymbol: "circle", lineDataSymbolSize: 8, showLegend: false,
    valAxisTitle: "Seconds per decision", catAxisTitle: "CEM iterations", valAxisMinVal: 0, valAxisMaxVal: Math.ceil(ymax / 10) * 10 + 5,
    catAxisMinVal: 0, catAxisMaxVal: 35, catAxisMajorUnit: 5, valAxisLabelFormatCode: "0", catAxisLabelFormatCode: "0",
  }, { errPlus: err, lastLabel: lastIdx, labelColors: HEX.ink3, trimSeriesPoints: { 2: 2 } });
  const rx = 9.45, rw = W - M - rx;
  stat(s, rx, TOP + 0.1, rw, `${f(fit.ms_per_candidate_iteration, 2)} ms`, `per sample-iteration; fit through origin, ${fit.n_points} configs, R² = ${f(fit.r2, 4)}, max deviation ${f(100 * fit.max_rel_dev, 1)}%`, { labelH: 0.95 });
  const ratios = OK.map((c) => c.p95_s / c.median_s);
  const worst = OK[ratios.indexOf(Math.max(...ratios))];
  stat(s, rx, TOP + 1.95, rw, `≤ ${f(Math.max(...ratios.filter((r, k) => OK[k] !== worst)), 2)}×`, `p95 / median, except ${cfgLabel(worst)} at ${f(worst.p95_s / worst.median_s, 2)}× (${f(worst.p95_s, 2)} s vs ${f(worst.median_s, 2)} s)`, { labelH: 0.75 });
  s.addShape(pres.shapes.RECTANGLE, { x: rx, y: TOP + 3.65, w: rw, h: 1.6, fill: { color: C.background2 }, line: { type: "none" } });
  text(s, [
    { text: "Cold first call (not plotted)", options: { bold: true, breakLine: true } },
    { text: `${range(coldVals, 1, " s")} across configurations; includes CUDA context, cuDNN/cuBLAS autotuning, and allocator growth.` },
  ], { x: rx + 0.2, y: TOP + 3.8, w: rw - 0.4, h: 1.35, fontSize: 13, color: C.text1, paraSpaceAfter: 4 });
  const missing = CFG.filter((c) => c.status !== "ok").map(cfgLabel);
  if (missing.length) text(s, `Pending: ${missing.join(", ")}`, { x: M + 0.1, y: TOP + 5.32, w: 8, h: 0.3, fontSize: 11, italic: true, color: HEX.muted });
}

// ---- 6. Job time vs one call ----
{
  const wf = REP.waterfall.filter((w) => w.duration_s >= 0.5);
  const measured = REP.waterfall.find((w) => w.label.startsWith("30 measured"));
  const share = measured.duration_s / REP.slurm_elapsed_s;
  const s = newSlide("CONTENT", `A representative 300×30 decision takes ${f(REP.median_s, 1)} s; 30 fill ${Math.round(100 * share)}% of the job`,
    `Source: task ${REP.task} of array ${T.array_job_id} (job ${REP.slurm_job_id}, ${REP.node}) · sacct Start/End + idle and call timestamps from ${REP.config_id}/`,
    "The waterfall reconstructs the whole Slurm task from timestamps: environment setup, the 10 s idle-power windows, Python start and checkpoint load, the cold first call, two warmups, the 30 measured calls, and result serialization. The segments add up to the sacct elapsed time. The table shows that fixed costs dominate the small configurations.");
  const colors = { "Cold first planning call": HEX.roll, "2 warmup calls": HEX.slate, "30 measured planning calls": HEX.ink };
  const cats = [...wf.map((w) => `${w.label}  ${f(w.duration_s, 1)} s`), `Slurm elapsed (sacct)  ${f(REP.slurm_elapsed_s, 0)} s`];
  const base = [...wf.map((w) => +w.start_s.toFixed(2)), 0];
  const dur = [...wf.map((w) => +w.duration_s.toFixed(2)), REP.slurm_elapsed_s];
  const ptColors = [...wf.map((w) => colors[w.label] || HEX.ink3[0]), HEX.muted];
  addChart(s, pres.charts.BAR, [{ name: "offset", labels: cats, values: base }, { name: "duration", labels: cats, values: dur }], {
    x: M, y: TOP, w: 8.1, h: 5.35, ...AX(), barDir: "bar", barGrouping: "stacked", title: `Slurm task timeline, ${cfgLabel(REP)} (seconds)`,
    chartColors: ["FFFFFF", HEX.ink], showLegend: false, catAxisOrientation: "maxMin", valAxisMinVal: 0, valAxisTitle: "Seconds since job start",
    showCatAxisTitle: false, valGridLine: { style: "none" }, barGapWidthPct: 40, catAxisLabelFontSize: 12,
  }, { noFillSeries: [0], dPtColors: { 1: ptColors } });
  const tx = 9.0, tw = W - M - tx;
  text(s, "Measured share of each Slurm task", { x: tx, y: TOP, w: tw, h: 0.35, fontSize: 15, bold: true });
  const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.slate, align: "right" } });
  const rows = [[{ text: "Config", options: { bold: true, color: HEX.slate } }, hdr("Slurm s"), hdr("Call s"), hdr("30 calls")]];
  CFG.forEach((c) => {
    if (c.status !== "ok") { rows.push([cfgLabel(c), { text: "pending", options: { color: HEX.muted, italic: true, align: "right", colspan: 3 } }]); return; }
    const m = c.waterfall.find((w) => w.label.startsWith("30 measured")).duration_s;
    const isRep = c === REP;
    const o = { align: "right", bold: isRep };
    rows.push([{ text: cfgLabel(c), options: { bold: isRep } }, { text: f(c.slurm_elapsed_s, 0), options: o }, { text: f(c.median_s, 1), options: o }, { text: `${Math.round((100 * m) / c.slurm_elapsed_s)}%`, options: o }]);
  });
  s.addTable(rows, { x: tx, y: TOP + 0.45, w: tw, colW: [0.95, 0.95, 0.85, tw - 2.75], rowH: 0.36, fontSize: 13, fontFace: "Calibri", color: HEX.ink, border: [{ type: "none" }, { type: "none" }, { pt: 0.5, color: HEX.grid }, { type: "none" }] });
  const fixed = OK.map((c) => c.waterfall.filter((w) => /launch|Python|Cold/.test(w.label)).reduce((a, w) => a + w.duration_s, 0));
  text(s, `Fixed cost per task (setup + model load + cold call): ${range(fixed, 0, " s")}. It outweighs the measured calls only for 100 samples at ≤ 10 iterations.`, { x: tx, y: 5.6, w: tw, h: 1.1, fontSize: 13, color: C.text2 });
}

// ---- 7. Stage breakdown (pending) ----
{
  const s = newSlide("CONTENT", "Planning-stage latency breakdown",
    "Planned run: profiling/dino_wm/pusht/slurm/dino_pusht_stages_a100.sbatch (profile_dino_pusht_planner.py --mode stages) · NVTX names from staged_plan()",
    "This slide needs the intrusive stage-timing run. It must not be inferred from the clean sweep, so the chart is left empty. The table maps each deck stage to the NVTX ranges that will be summed.");
  const rows = [[{ text: "Stage", options: { bold: true, color: HEX.slate } }, { text: "NVTX / CUDA-event ranges summed", options: { bold: true, color: HEX.slate } }]];
  const S = [
    ["Preprocessing", HEX.pre, "preprocess/current, preprocess/goal, transfer/h2d"],
    ["DINO encoding", HEX.dino, "goal_encode, wm/initial_encode (×N per iteration)"],
    ["Sampling", HEX.cem, "cem/init, cem/expand_inputs, cem/sample_actions"],
    ["World-model rollout", HEX.roll, "wm/predict_step_k, wm/predict_final, wm/*concat*"],
    ["Cost evaluation", HEX.cost, "cem/objective"],
    ["Elite selection + update", HEX.cem, "cem/sort_topk, cem/update_distribution, host_scalar_sync"],
    ["Action selection", HEX.cem, "action_select"],
  ];
  S.forEach(([n, c, r]) => rows.push([{ text: n, options: { bold: true, color: "FFFFFF", fill: { color: c } } }, { text: r, options: { color: HEX.ink } }]));
  s.addTable(rows, { x: M, y: TOP, w: 6.0, colW: [2.15, 3.85], rowH: 0.52, fontSize: 13, fontFace: "Calibri", border: { type: "solid", pt: 0.75, color: "FFFFFF" }, valign: "middle", fill: { color: C.background2 } });
  pending(s, 7.0, TOP, W - M - 7.0, 8 * 0.52, "100% and absolute stacked bars by stage", "Low (100×5), representative (300×30), and high (600×30) CEM points. Requires the intrusive per-stage run; stage shares are not derived from the clean timing sweep.", "stage breakdown");
  text(s, "Expected input to this chart: ≥ 30 calls per point, CUDA-event medians per range, separate from clean-timing statistics.", { x: M, y: 6.0, w: CW, h: 0.4, fontSize: 13, italic: true, color: C.text2 });
}

// ---- 7b. World-model module and pass breakdown (batch 1, Oct 5 characterization) ----
{
  const wm = T.wm_components, ms = wm.mean_ms;
  const small = ms.proprio_encoder + ms.action_encoder + ms.input_h2d_transfer + (ms.combined_context_encode - ms.visual_encoder - ms.proprio_encoder - ms.action_encoder);
  const mod = [
    [`DINOv2 visual encoder (${wm.history_frames} frames)`, ms.visual_encoder, HEX.dino],
    ["ViT predictor, one step", ms.one_predictor_step, HEX.roll],
    ["Decoder, one frame", ms.decode_one_frame, HEX.ink3[1]],
    ["Proprio + action encoders, concat, H2D", small, HEX.ink3[0]],
  ];
  const nPred = wm.predictor_calls_per_pass;
  const encOther = ms.combined_context_encode - ms.visual_encoder;
  const pass = [
    ["DINOv2 visual encode", ms.visual_encoder, HEX.dino],
    ["Proprio/action encode + concat", encOther, HEX.ink3[0]],
    [`ViT predictor × ${nPred} calls`, nPred * ms.one_predictor_step, HEX.roll],
  ];
  const sumPass = pass.reduce((a, x) => a + x[1], 0);
  const measured = ms.native_full_encode_rollout_h5;
  const predShare = (nPred * ms.one_predictor_step) / sumPass;
  const s = newSlide("CONTENT", "Batch-1 world-model microbenchmark: predictor dominates the measured pass",
    `Source: job ${wm.slurm_job_id} · ${wm.source} · CUDA-event means, batch 1, 100–200 repeats, TF32 matmul ${wm.allow_tf32 ? "enabled" : "disabled"}`,
    `Separate batch-1 microbenchmark, not planner-stage attribution. Left: each module timed alone. Right: model.rollout with ${wm.history_frames} history frames and horizon ${wm.horizon}: one context encode plus ${nPred} predictor calls. Isolated component times sum to ${f(sumPass, 1)} ms; the directly measured pass is ${f(measured, 1)} ms. By the component sum, the predictor is ${Math.round(100 * predShare)}% and DINO encoding is ${Math.round((100 * ms.visual_encoder) / sumPass)}%. The decoder is not on the CEM planning path.`);
  const pie = (x, title, rows, total) => {
    addChart(s, pres.charts.PIE, [{ name: title, labels: rows.map((r) => `${r[0]} · ${f(r[1], 2)} ms`), values: rows.map((r) => +r[1].toFixed(3)) }], {
      x, y: TOP, w: 5.95, h: 4.45, ...AX(), title, chartColors: rows.map((r) => r[2]), layout: { x: 0.25, y: 0.11, w: 0.5, h: 0.58 }, showPercent: true, showValue: false, showLegend: true,
      legendPos: "b", dataLabelPosition: "bestFit", dataLabelColor: "FFFFFF", dataLabelFontSize: 13, dataLabelFontBold: true, firstSliceAng: 0,
    });
    text(s, total, { x, y: TOP + 4.5, w: 5.95, h: 0.35, fontSize: 13, color: C.text2, align: "center" });
  };
  pie(M, "World-model modules, one call each", mod, `Sum of one call per module: ${f(mod.reduce((a, r) => a + r[1], 0), 1)} ms`);
  pie(W - M - 5.95, "One end-to-end pass: encode + H=5 rollout", pass, `Separate components sum to ${f(sumPass, 1)} ms · directly measured pass ${f(measured, 1)} ms`);
  text(s, "Historical batch-1 run: 3 history frames, TF32 enabled. Planner sweep: FP32 tensors and released model path; TF32 backend state was not recorded.", { x: M, y: 6.43, w: CW, h: 0.48, fontSize: 12, italic: true, color: C.text2 });
}

// ---- 8. Memory / CPU / transfers ----
{
  const m600 = OK.filter((c) => c.samples === 600);
  const top = OK.reduce((a, c) => (c.gpu_reserved_gib > a.gpu_reserved_gib ? c : a));
  const cap = 40441 / 1024;
  const s = newSlide("CONTENT", `GPU memory scales with samples only: ${top.samples} samples reserve ${f(top.gpu_reserved_gib, 1)} GiB`, SRC_SWEEP,
    "Peak allocated is torch.cuda.max_memory_allocated; reserved is the caching allocator's footprint and is not active tensor memory. Values are identical across iterations, so memory is set by sample count. CPU RSS is flat. Process CPU time is about equal to wall time—roughly one CPU-core equivalent on average. Nsight Systems is needed to separate launch work from synchronization.");
  const cats = OK.map(cfgLabel);
  addChart(s, pres.charts.BAR, [
    { name: "GPU peak allocated", labels: cats, values: OK.map((c) => +c.gpu_alloc_gib.toFixed(2)) },
    { name: "GPU peak reserved", labels: cats, values: OK.map((c) => +c.gpu_reserved_gib.toFixed(2)) },
    { name: "CPU peak RSS", labels: cats, values: OK.map((c) => +c.cpu_rss_gib.toFixed(2)) },
  ], {
    x: M, y: TOP, w: 7.6, h: 4.3, ...AX(), barDir: "col", barGrouping: "clustered", title: `Peak memory by configuration (GiB; A100 capacity ${f(cap, 1)} GiB)`,
    chartColors: [HEX.ink, HEX.ink3[0], HEX.roll], showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 40, valAxisMajorUnit: 10,
    valAxisTitle: "GiB", catAxisTitle: "samples × iterations", showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", dataLabelFontSize: 9, barGapWidthPct: 60,
  });
  const ratio = OK.map((c) => c.cpu_over_wall);
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 5.95, w: 7.6, h: 0.85, fill: { color: C.background2 }, line: { type: "none" } });
  text(s, [
    { text: `CPU: RSS ${range(OK.map((c) => c.cpu_rss_gib), 2, " GiB")}; process CPU time ÷ wall time = ${range(ratio, 2)}.`, options: { bold: true, breakLine: true } },
    { text: "About one CPU-core equivalent on average; launch versus synchronization time is not yet resolved." },
  ], { x: M + 0.2, y: 6.00, w: 7.2, h: 0.76, fontSize: 14, valign: "middle" });
  pending(s, 8.6, TOP, W - M - 8.6, 5.3, "CPU/GPU swimlane with H2D and D2H copies", "Nsight Systems excerpt of one planning call: copy durations and bytes, plus whether host time is kernel launch work or synchronization.", "swimlane");
}

// ---- 9. Timeline + kernel Pareto (pending) ----
{
  const s = newSlide("CONTENT", "GPU timeline and kernel concentration",
    "Planned run: profiling/dino_wm/pusht/slurm/dino_pusht_nsys_a100.sbatch (nsys --trace=cuda,nvtx,osrt,cudnn,cublas, cudaProfilerApi capture range)",
    "Requires the Nsight Systems run. The top panel will be a cropped timeline of one representative call with NVTX stage ranges over CUDA kernels; the bottom will be a Pareto of kernel families with a 95% cutoff.");
  pending(s, M, TOP, CW, 2.35, "Nsight Systems timeline, one 300×30 call", "NVTX stage ranges (stage colors) above the CUDA kernel row; cropped to a single CEM iteration so kernel names stay legible.", "timeline");
  pending(s, M, TOP + 2.6, 7.6, 2.6, "Pareto of kernel families by total GPU time", "Cumulative-time line with a marked 95% cutoff; raw templated kernel names go to appendix A4.", "pareto");
  text(s, [
    { text: "Kernel families to group into", options: { bold: true, breakLine: true } },
    { text: "GEMM", options: { bullet: true, breakLine: true } },
    { text: "Convolution (DINO patch embed)", options: { bullet: true, breakLine: true } },
    { text: "Attention / softmax", options: { bullet: true, breakLine: true } },
    { text: "Reduction and normalization", options: { bullet: true, breakLine: true } },
    { text: "Sort / top-k", options: { bullet: true, breakLine: true } },
    { text: "Elementwise and copy", options: { bullet: true } },
  ], { x: 8.6, y: TOP + 2.6, w: W - M - 8.6, h: 2.6, fontSize: 14, paraSpaceAfter: 4 });
}

// ---- 10. Roofline (pending) ----
{
  const s = newSlide("CONTENT", "Compute and memory characteristics of dominant kernels",
    "A100-SXM4-40GB peaks from the NVIDIA A100 datasheet · metrics planned from Nsight Compute on a few representative calls, not all 30 repetitions",
    "Requires Nsight Compute on the kernels that cover 95% of GPU time. Roofs are fixed by the A100 datasheet; achieved points are pending.");
  pending(s, M, TOP, 6.6, 4.4, "Roofline scatter of dominant kernel families", "Arithmetic intensity (FLOP/byte) vs achieved TFLOP/s; point size = total kernel time, color = stage.", "roofline");
  text(s, "Roofs to draw: FP32 19.5 TFLOP/s · TF32 tensor 156 TFLOP/s · HBM2 1,555 GB/s (FP32 ridge ≈ 12.5 FLOP/byte).", { x: M, y: TOP + 4.55, w: 6.6, h: 0.65, fontSize: 13, color: C.text2 });
  const hdr = ["Kernel family", "Occupancy", "DRAM GB/s", "L2 hit", "Tensor util", "Top stall"].map((t) => ({ text: t, options: { bold: true, color: HEX.slate } }));
  const fam = ["GEMM", "Attention", "Convolution", "Reduction", "Sort / top-k", "Elementwise"];
  const rows = [hdr, ...fam.map((n) => [n, ...Array(5).fill({ text: "—", options: { color: HEX.pendLine, align: "center" } })])];
  text(s, "— = pending Nsight Compute run", { x: 7.5, y: TOP + 7 * 0.48 + 0.15, w: W - M - 7.5, h: 0.3, fontSize: 12, italic: true, color: HEX.muted });
  s.addTable(rows, { x: 7.5, y: TOP, w: W - M - 7.5, colW: [1.3, 1.05, 0.9, 0.65, 0.75, 0.58], rowH: 0.48, fontSize: 12, fontFace: "Calibri", color: HEX.ink, border: [{ type: "none" }, { type: "none" }, { pt: 0.5, color: HEX.grid }, { type: "none" }] });
}

// ---- 11. Power and energy ----
{
  const pt = REP.power_trace;
  const s = newSlide("CONTENT", `The GPU holds ~${f(REP.mean_power_w, 0)} W through the whole call, so energy tracks latency`,
    `Source: nvidia-smi power.draw at 100 ms, trapezoid-integrated over each call window; idle = mean of 10 s windows before and after · array ${T.array_job_id}`,
    `Top: the median ${cfgLabel(REP)} call (repeat ${pt.call_repeat}) with 2 s of context; power sits near the 400 W limit from the first to the last CEM iteration. Bottom: median energy per decision, split into the idle baseline times duration and the dynamic energy above it. CPU energy was not logged in this run, so it is not shown or estimated.`);
  const pts = pt.points;
  addChart(s, pres.charts.SCATTER, [
    { name: "t", values: pts.map((p) => p.t_s) },
    { name: "GPU power", values: pts.map((p) => p.power_w) },
    { name: "Idle baseline", values: pts.map(() => +pt.idle_w.toFixed(1)) },
    { name: "Power limit 400 W", values: pts.map(() => 400) },
  ], {
    x: M, y: TOP - 0.05, w: 8.6, h: 2.75, ...AX(), title: `GPU power during one ${cfgLabel(REP)} decision (W, 100 ms samples)`,
    chartColors: [HEX.ink, HEX.ink3[0], HEX.roll], lineSize: 1.25, lineDataSymbol: "none", showLegend: true, legendPos: "r",
    valAxisMinVal: 0, valAxisMaxVal: 500, valAxisMajorUnit: 100, valAxisTitle: "W", catAxisTitle: "Seconds from call start",
    catAxisMinVal: -5, catAxisMaxVal: Math.ceil(pt.call_duration_s / 5) * 5 + 5, catAxisMajorUnit: 5, catAxisLabelFormatCode: "0",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, legendFontSize: 11,
  }, { dash: [1, 2] });
  text(s, "NVTX stage bands: pending stage run", { x: M + 0.9, y: TOP + 2.72, w: 5, h: 0.25, fontSize: 11, italic: true, color: HEX.muted });
  const cats = OK.map((c) => `${cfgLabel(c)}`);
  addChart(s, pres.charts.BAR, [
    { name: "Above idle (dynamic)", labels: cats, values: OK.map((c) => Math.round(c.dynamic_energy_j)) },
    { name: "Idle baseline × duration", labels: cats, values: OK.map((c) => Math.round(c.energy_j - c.dynamic_energy_j)) },
  ], {
    x: M, y: TOP + 2.95, w: 8.6, h: 2.5, ...AX(), barDir: "col", barGrouping: "stacked", title: "Median GPU energy per decision (J)",
    chartColors: [HEX.ink, HEX.ink3[0]], showLegend: true, legendPos: "r", valAxisMinVal: 0, valAxisTitle: "J", showCatAxisTitle: false,
    showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "#,##0", dataLabelFontSize: 9, valAxisLabelFormatCode: "#,##0", barGapWidthPct: 50,
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, legendFontSize: 11,
  }, { labelColors: ["FFFFFF", HEX.ink], hideLabels: [1] });
  const rx = 9.6, rw = W - M - rx;
  stat(s, rx, TOP, rw, `${f(REP.energy_j / 1000, 1)} kJ`, `GPU energy per representative ${cfgLabel(REP)} decision; ${f(REP.dynamic_energy_j / 1000, 1)} kJ above idle`, { labelH: 0.75 });
  stat(s, rx, TOP + 1.65, rw, range(OK.map((c) => c.j_per_candidate_iteration), 2, " J"), "per sample-iteration across all completed configs", { size: 30, labelH: 0.55 });
  text(s, [
    { text: `Idle ${range(OK.map((c) => c.idle_w), 0, " W")}; mean in-call ${range(OK.map((c) => c.mean_power_w), 0, " W")}; GPU util ${range(OK.map((c) => c.gpu_util_pct), 0, "%")}.`, options: { breakLine: true } },
    { text: "CPU energy was not logged; the process averaged about one CPU-core equivalent (slide 9).", options: { italic: true } },
  ], { x: rx, y: TOP + 3.1, w: rw, h: 2.2, fontSize: 13, color: C.text2, paraSpaceAfter: 8 });
}

// ---- 12. Cost surface ----
{
  const s = newSlide("CONTENT", "Cost tracks N × I; 100×5 is cheapest, but task quality was not measured", SRC_SWEEP,
    "Same row and column order in all three maps. Peak GPU memory is included because it changes by about 6x across sample counts. No cell is called optimal: this study has no task-success metric, so it identifies the least expensive configuration and the scaling trends only.");
  const maps = [
    ["Median latency (s)", (c) => c.median_s, (v) => f(v, 1)],
    ["GPU energy (J)", (c) => c.energy_j, (v) => f(v, 0)],
    ["Peak GPU allocation (GiB)", (c) => c.gpu_alloc_gib, (v) => f(v, 1)],
  ];
  const tw = 3.7, gap = (CW - 3 * tw) / 2;
  maps.forEach(([title, val, fmt], k) => {
    const x = M + k * (tw + gap);
    const vals = OK.map(val);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    text(s, title, { x, y: TOP, w: tw, h: 0.4, fontSize: 16, bold: true });
    const h = (t) => ({ text: t, options: { bold: true, color: HEX.slate, align: "center", fill: { color: "FFFFFF" } } });
    const rows = [[h("N \\ I"), ...ITERS.map((i) => h(String(i)))]];
    SAMPLES.forEach((sN) => {
      const r = [h(String(sN))];
      ITERS.forEach((i) => {
        const c = get(sN, i);
        if (c.status !== "ok") { r.push({ text: "pending", options: { fill: { color: HEX.pendFill }, color: HEX.pendLine, italic: true, fontSize: 12, align: "center" } }); return; }
        const cf = cellFill(val(c), lo, hi);
        r.push({ text: fmt(val(c)), options: { fill: { color: cf.fill }, color: cf.dark ? "FFFFFF" : HEX.ink, bold: true, align: "center" } });
      });
      rows.push(r);
    });
    s.addTable(rows, { x, y: TOP + 0.5, w: tw, colW: [0.75, ...Array(3).fill((tw - 0.75) / 3)], rowH: [0.45, 1.0, 1.0, 1.0], fontSize: 16, fontFace: "Calibri", border: { type: "solid", pt: 2, color: "FFFFFF" }, valign: "middle" });
  });
  text(s, [
    { text: "Rows: samples N. Columns: iterations I. Shading is linear within each map, from the lowest to the highest completed cell.", options: { breakLine: true } },
    { text: "Latency and energy track N × I; memory depends on N only. Without a success-rate metric, no cell can be called optimal." },
  ], { x: M, y: 5.7, w: CW, h: 1.0, fontSize: 14, color: C.text2, paraSpaceAfter: 6 });
}

// =============================== CONCLUSION ===============================
addSection("Conclusion");

// ---- 13. Findings ----
{
  const s100 = OK.filter((c) => c.samples === 100).map((c) => c.ms_per_candidate_iteration);
  const sBig = OK.filter((c) => c.samples > 100).map((c) => c.ms_per_candidate_iteration);
  const memBy = SAMPLES.map((sN) => OK.find((c) => c.samples === sN)).filter(Boolean);
  const perSample = memBy.length > 1 ? ((memBy[memBy.length - 1].gpu_alloc_gib - memBy[0].gpu_alloc_gib) * 1024) / (memBy[memBy.length - 1].samples - memBy[0].samples) : null;
  const s = newSlide("CONTENT_DARK", "Findings and implications for edge hardware", SRC_SWEEP,
    "Three measured findings, each tied to a number on an earlier slide. The design responses are hypotheses to test, not predictions; Jetson-class implications stay qualitative until the model runs on a Jetson or is projected with an explicit roofline and memory model.");
  const F = [
    [`${f(fit.ms_per_candidate_iteration, 1)} ms`, `per sample-iteration for N=100 (${range(s100, 2)} ms) and larger (${range(sBig, 2)} ms). Throughput is nearly constant from 100 to 600 samples; Nsight analysis is required to identify the limiting resource.`],
    [`${f(REP.energy_j / 1000, 1)} kJ`, `GPU energy per representative ${cfgLabel(REP)} decision, at ~${f(REP.mean_power_w, 0)} W for ${f(REP.median_s, 0)} s; ${range(OK.map((c) => c.j_per_candidate_iteration), 1, " J")} per sample-iteration.`],
    [`${f(memBy[memBy.length - 1].gpu_alloc_gib, 1)} GiB`, `peak allocated at ${memBy[memBy.length - 1].samples} samples (${memBy.map((c) => f(c.gpu_alloc_gib, 1)).join(" → ")} GiB), about ${f(perSample, 0)} MiB per sample.`],
  ];
  F.forEach(([big, t], k) => {
    const y = TOP + k * 1.62;
    text(s, big, { x: M, y, w: 2.3, h: 0.7, fontSize: 32, bold: true, color: "FFFFFF", valign: "top" });
    text(s, t, { x: M + 2.45, y: y + 0.05, w: 3.75, h: 1.45, fontSize: 14, color: HEX.darkText });
  });
  const rx = 7.1, rw = W - M - rx;
  text(s, "Bottleneck → design response to test", { x: rx, y: TOP, w: rw, h: 0.4, fontSize: 16, bold: true, color: "FFFFFF" });
  const R = [
    ["Work ∝ N × I; source re-encodes the current observation with DINO for all N copies each iteration", "Encode once and broadcast the latent; reduced precision for the predictor"],
    ["Memory ∝ N (~60 MiB per sample)", "Chunk the N rollouts to bound peak memory on shared-memory edge SoCs"],
    ["Process averages about one CPU-core equivalent per call", "Launch work vs synchronization is unknown: use Nsight Systems before considering fusion or CUDA graphs"],
  ];
  R.forEach(([a, b], k) => {
    const y = TOP + 0.5 + k * 1.25;
    s.addShape(pres.shapes.RECTANGLE, { x: rx, y, w: rw, h: 1.1, fill: { color: "263241" }, line: { type: "none" } });
    text(s, a, { x: rx + 0.15, y: y + 0.08, w: 2.6, h: 0.95, fontSize: 12, color: HEX.darkText, valign: "middle" });
    arrow(s, rx + 2.82, y + 0.55, rx + 3.12, y + 0.55, HEX.roll, { width: 1.5 });
    text(s, b, { x: rx + 3.2, y: y + 0.08, w: rw - 3.32, h: 0.95, fontSize: 12, bold: true, color: "FFFFFF", valign: "middle" });
  });
  text(s, [
    { text: "Next experiment: ", options: { bold: true, color: HEX.roll } },
    { text: "stage timing, Nsight Systems, and Nsight Compute at 100×5, 300×30, and 600×30; then measure 100×5 on a Jetson Orin before projecting edge latency.", options: { color: "FFFFFF" } },
  ], { x: M, y: 6.25, w: CW, h: 0.55, fontSize: 14 });
}

// ================================ APPENDIX ================================
addSection("Appendix");

// ---- A1 ----
{
  const s = newSlide("CONTENT", "A1 · Hardware and software environment", `Source: nvidia_smi_start.txt, lscpu.txt, and sweep JSON metadata in ${T.result_path}/*/`,
    "Environment captured by each Slurm task at start; identical across the completed tasks except the node name.");
  const kv = [
    ["GPU", `${META.gpu}, 108 SMs, 40,441 MiB, 400 W limit; driver ${T.driver_version}`],
    ["CPU allocation", `8 cores of ${T.cpu_model}; 96 GB host memory`],
    ["Framework", `PyTorch ${META.torch_version}, CUDA runtime ${META.cuda_version}, Python ${META.python}; xFormers unavailable`],
    ["Model", `DINO-WM PushT, ${f(META.parameter_count / 1e6, 1)} M parameters, encoder ${META.encoder_source}, ${META.image_size}×${META.image_size} input`],
    ["Checkpoint", `model_latest.pth (epoch ${META.checkpoint_epoch}), sha256 ${META.checkpoint_sha256.slice(0, 16)}…`],
    ["Precision", META.precision],
    ["Code", `hwwm-characterization ${T.commits.repo.slice(0, 7)} · dino_wm ${T.commits.dino_wm.slice(0, 7)}`],
    ["Inputs", META.input_source],
    ["Profilers", "nvidia-smi (NVML) power sampling at 100 ms; Nsight Systems and Nsight Compute (nvhpc/26.5) not yet run"],
  ];
  s.addTable(kv.map(([k, v]) => [{ text: k, options: { bold: true, color: HEX.slate } }, v]), { x: M, y: TOP, w: CW, colW: [2.2, CW - 2.2], rowH: 0.52, fontSize: 14, fontFace: "Calibri", color: HEX.ink, border: [{ type: "none" }, { type: "none" }, { pt: 0.5, color: HEX.grid }, { type: "none" }], valign: "middle" });
}

// ---- A2 ----
{
  const s = newSlide("CONTENT", "A2 · Complete sweep results", SRC_SWEEP,
    "Every number in the result charts comes from this table. Latency statistics use n=30 measured calls after two warmups; energy is the median over those calls.");
  const H = ["N×I", "Slurm s", "Cold s", "Median s", "p95 s", "p99 s", "GPU alloc GiB", "GPU resv GiB", "CPU RSS GiB", "Mean W", "Energy J", "Dyn. J"];
  const rows = [H.map((t) => ({ text: t, options: { bold: true, color: HEX.slate, align: "right" } }))];
  rows[0][0].options.align = "left";
  CFG.forEach((c) => {
    if (c.status !== "ok") { rows.push([cfgLabel(c), { text: `pending (Slurm state ${c.slurm_state})`, options: { colspan: 11, italic: true, color: HEX.muted } }]); return; }
    const v = [c.slurm_elapsed_s, c.cold_s, c.median_s, c.p95_s, c.p99_s, c.gpu_alloc_gib, c.gpu_reserved_gib, c.cpu_rss_gib, c.mean_power_w, c.energy_j, c.dynamic_energy_j];
    const d = [0, 1, 2, 2, 2, 2, 2, 2, 0, 0, 0];
    rows.push([cfgLabel(c), ...v.map((x, k) => ({ text: f(x, d[k]), options: { align: "right" } }))]);
  });
  s.addTable(rows, { x: M, y: TOP, w: CW, colW: [0.8, ...Array(11).fill((CW - 0.8) / 11)], rowH: [0.64, ...Array(9).fill(0.45)], fontSize: 13, fontFace: "Calibri", color: HEX.ink, border: [{ type: "none" }, { type: "none" }, { pt: 0.5, color: HEX.grid }, { type: "none" }], valign: "middle" });
}

// ---- A3 ----
{
  const s = newSlide("CONTENT", "A3 · Profiler configuration and metric definitions", "Source: profiling/dino_wm/pusht/slurm and profiling/dino_wm/pusht/analyze_dino_pusht_results.py",
    "Definitions behind each metric. Nsight Compute metric sets are listed as planned because that run has not been configured yet.");
  const kv = [
    ["Clean latency", "CUDA events + wall clock around one planner.plan() call; 2 warmup, 30 measured; cold first call reported separately"],
    ["Percentiles", "Nearest-rank p95 / p99 over the 30 measured calls"],
    ["NVML power", "nvidia-smi --loop-ms=100: power.draw, utilization, memory used, SM/memory clocks, temperature"],
    ["Energy", "Trapezoidal integral of power.draw over each call's [start, end]; median across the 30 calls"],
    ["Idle baseline", "Mean power over 10 s sleeps before and after the Python process; dynamic = energy − idle × duration"],
    ["Memory", "torch.cuda max_memory_allocated / max_memory_reserved; ru_maxrss for CPU"],
    ["Nsight Systems (planned)", "--trace=cuda,nvtx,osrt,cudnn,cublas --sample=cpu --cpuctxsw=process-tree, cudaProfilerApi capture range"],
    ["Nsight Compute (planned)", "Kernels covering ≥ 95% of GPU time; SpeedOfLight, Occupancy, MemoryWorkloadAnalysis, WarpStateStats"],
    ["Boundary", "Simulator-shaped observation + goal arrays → selected five-action chunk; simulator and file I/O excluded"],
  ];
  s.addTable(kv.map(([k, v]) => [{ text: k, options: { bold: true, color: HEX.slate } }, v]), { x: M, y: TOP, w: CW, colW: [2.6, CW - 2.6], rowH: 0.50, fontSize: 14, fontFace: "Calibri", color: HEX.ink, border: [{ type: "none" }, { type: "none" }, { pt: 0.5, color: HEX.grid }, { type: "none" }], valign: "middle" });
}

// ---- A4 ----
{
  const s = newSlide("CONTENT", "A4 · Kernel details and limitations", null,
    "The raw ranked kernel table fills in after Nsight Systems. Limitations apply to every result in the deck.");
  pending(s, M, TOP, 5.6, 5.1, "Ranked raw kernel table", "Full templated kernel names, family, calls, total and mean GPU time, and cumulative share, exported from the nsys stats report for the 300×30 call.", "kernel table");
  text(s, [
    { text: "Limitations", options: { bold: true, fontSize: 18, breakLine: true } },
    { text: "Inputs are deterministic, simulator-shaped arrays; the PushT simulator and its time are excluded.", options: { bullet: true, breakLine: true } },
    { text: "Planner sweep used FP32 tensors and the released model path; TF32 backend state was not recorded. The separate batch-1 microbenchmark enabled TF32.", options: { bullet: true, breakLine: true } },
    { text: "NVML power is sampled every 100 ms, so sub-100 ms stage energy is not resolvable without stage alignment.", options: { bullet: true, breakLine: true } },
    { text: "Instrumented runs (stages, Nsight) add overhead; they are reported apart from clean timing.", options: { bullet: true, breakLine: true } },
    { text: "CPU energy was not logged.", options: { bullet: true, breakLine: true } },
    { text: "Results are specific to one A100-SXM4-40GB; each configuration ran once, on potentially different Delta nodes, so cross-node variability was not replicated.", options: { bullet: true, breakLine: true } },
    { text: `${9 - OK.length} of 9 configurations still pending at freeze time (${T.frozen_at}).`, options: { bullet: true } },
  ], { x: 6.7, y: TOP, w: W - M - 6.7, h: 5.1, fontSize: 14, color: C.text1, paraSpaceAfter: 8 });
}

// ============================ chart post-processing ============================
function serBlocks(xml) {
  return xml.split(/(?=<c:ser>)/);
}
function postChart(xml, post) {
  // PptxGenJS emits one-level category labels as multi-level caches. Normalize
  // them to ordinary string caches so the chart/workbook contract is portable.
  xml = xml.replace(
    /<c:multiLvlStrRef>\s*<c:f>([\s\S]*?)<\/c:f>\s*<c:multiLvlStrCache>\s*<c:ptCount val="(\d+)"\/>\s*<c:lvl>([\s\S]*?)<\/c:lvl>\s*<\/c:multiLvlStrCache>\s*<\/c:multiLvlStrRef>/g,
    '<c:strRef><c:f>$1</c:f><c:strCache><c:ptCount val="$2"/>$3</c:strCache></c:strRef>',
  );
  // drop empty numeric points (pptxgenjs writes <c:v></c:v> for null)
  xml = xml.replace(/<c:pt idx="\d+"><c:v><\/c:v><\/c:pt>/g, "");
  const parts = serBlocks(xml);
  let k = -1;
  const out = parts.map((p, n) => {
    if (n === 0) return p;
    k += 1;
    if (post.noFillSeries && post.noFillSeries.includes(k)) {
      p = p.replace(/<c:spPr>[\s\S]*?<\/c:spPr>/, '<c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>');
      p = p.replace(/<c:dLbls>[\s\S]*?<\/c:dLbls>/, "");
    }
    if (post.dPtColors && post.dPtColors[k]) {
      const pts = post.dPtColors[k].map((col, i) => `<c:dPt><c:idx val="${i}"/><c:invertIfNegative val="0"/><c:bubble3D val="0"/><c:spPr><a:solidFill><a:srgbClr val="${col}"/></a:solidFill></c:spPr></c:dPt>`).join("");
      const anchor = p.includes("<c:dLbls>") ? "<c:dLbls>" : "<c:cat>";
      p = p.replace(anchor, pts + anchor);
    }
    if (post.dash && post.dash.includes(k)) p = p.replace(/<a:prstDash val="solid"\/>/, '<a:prstDash val="dash"/>');
    if (post.hideLabels && post.hideLabels.includes(k)) p = p.replace(/<c:dLbls>[\s\S]*?<\/c:dLbls>/, (d) => d.replace('<c:showVal val="1"/>', '<c:showVal val="0"/>'));
    if (post.labelColors && post.labelColors[k] && !post.lastLabel) {
      p = p.replace(/(<c:dLbls>[\s\S]*?<a:defRPr[^>]*>\s*<a:solidFill>\s*<a:srgbClr val=")[0-9A-Fa-f]{6}/, `$1${post.labelColors[k]}`);
    }
    if (post.lastLabel) {
      const idx = post.lastLabel[k];
      const col = post.labelColors[k];
      const lbl = idx < 0 ? "" : `<c:dLbls><c:dLbl><c:idx val="${idx}"/><c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr><c:txPr><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:defRPr sz="1300" b="1"><a:solidFill><a:srgbClr val="${col === HEX.ink3[0] ? "8C99A6" : col}"/></a:solidFill><a:latin typeface="+mn-lt"/></a:defRPr></a:pPr><a:endParaRPr lang="en-US"/></a:p></c:txPr><c:dLblPos val="r"/><c:showLegendKey val="0"/><c:showVal val="0"/><c:showCatName val="0"/><c:showSerName val="1"/><c:showPercent val="0"/><c:showBubbleSize val="0"/></c:dLbl><c:showLegendKey val="0"/><c:showVal val="0"/><c:showCatName val="0"/><c:showSerName val="0"/><c:showPercent val="0"/><c:showBubbleSize val="0"/></c:dLbls>`;
      if (/<c:dLbls>[\s\S]*?<\/c:dLbls>/.test(p)) p = p.replace(/<c:dLbls>[\s\S]*?<\/c:dLbls>/, lbl);
      else p = p.replace("<c:xVal>", lbl + "<c:xVal>");
    }
    if (post.errPlus) {
      const v = post.errPlus[k];
      const pts = v.map((x, i) => `<c:pt idx="${i}"><c:v>${x.toFixed(4)}</c:v></c:pt>`).join("");
      const col = post.labelColors ? post.labelColors[k] : HEX.ink;
      const eb = `<c:errBars><c:errDir val="y"/><c:errBarType val="plus"/><c:errValType val="cust"/><c:noEndCap val="0"/><c:plus><c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="${v.length}"/>${pts}</c:numLit></c:plus><c:minus><c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="1"/><c:pt idx="0"><c:v>0</c:v></c:pt></c:numLit></c:minus><c:spPr><a:ln w="15875"><a:solidFill><a:srgbClr val="${col}"/></a:solidFill></a:ln></c:spPr></c:errBars>`;
      p = p.replace("<c:xVal>", eb + "<c:xVal>");
    }
    const keep = post.trimSeriesPoints && post.trimSeriesPoints[k];
    if (keep) {
      p = p.replace(/<c:(xVal|yVal)>([\s\S]*?)<\/c:\1>/g, (block, role, body) => {
        body = body.replace(/<c:pt idx="(\d+)">[\s\S]*?<\/c:pt>/g, (point, index) => +index < keep ? point : "");
        body = body.replace(/<c:ptCount val="\d+"\/>/, `<c:ptCount val="${keep}"/>`);
        body = body.replace(/(<c:f>[^<]*\$\d+:\$[A-Z]+\$)\d+(<\/c:f>)/, `$1${keep + 1}$2`);
        return `<c:${role}>${body}</c:${role}>`;
      });
    }
    return p;
  });
  return out.join("");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  const names = Object.keys(zip.files).filter((n) => /^ppt\/charts\/chart\d+\.xml$/.test(n)).sort((a, b) => +a.match(/\d+/)[0] - +b.match(/\d+/)[0]);
  if (names.length !== chartPost.length) throw new Error(`expected ${chartPost.length} charts, found ${names.length}`);
  for (let n = 0; n < names.length; n++) {
    let xml = await zip.file(names[n]).async("string");
    const want = chartPost[n].title.replace(/&/g, "&amp;").slice(0, 20);
    if (!xml.includes(want)) throw new Error(`${names[n]} does not hold chart "${chartPost[n].title}"`);
    xml = postChart(xml, chartPost[n].post);
    zip.file(names[n], xml);
  }
  // PptxGenJS can leave content-type overrides for slide masters that are not
  // present in the package. Remove only those stale entries so strict OOXML
  // integrity validators do not report nonexistent parts.
  let contentTypes = await zip.file("[Content_Types].xml").async("string");
  contentTypes = contentTypes.replace(
    /<Override PartName="\/ppt\/slideMasters\/slideMaster(\d+)\.xml" ContentType="[^"]+"\/>/g,
    (entry, number) => zip.file(`ppt/slideMasters/slideMaster${number}.xml`) ? entry : "",
  );
  zip.file("[Content_Types].xml", contentTypes);

  // The waterfall chart uses literal zero offsets at its first and final rows.
  // PptxGenJS serializes those workbook cells as empty <v/> nodes even though
  // the chart cache correctly contains zero. Restore the numeric zeros so the
  // embedded workbook and chart cache agree.
  const waterfallWorkbook = "ppt/embeddings/Microsoft_Excel_Worksheet2.xlsx";
  if (zip.file(waterfallWorkbook)) {
    const workbook = await JSZip.loadAsync(await zip.file(waterfallWorkbook).async("nodebuffer"));
    const sheetName = "xl/worksheets/sheet1.xml";
    let sheet = await workbook.file(sheetName).async("string");
    sheet = sheet.replace(/(<c r="B(?:2|10)"[^>]*>\s*<v>)\s*(<\/v>)/g, "$10$2");
    workbook.file(sheetName, sheet);
    zip.file(waterfallWorkbook, await workbook.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  }
  fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
