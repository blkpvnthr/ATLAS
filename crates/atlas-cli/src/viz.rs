//! Generates a self-contained Q-sphere visualization harness.
//!
//! This is the *isolated scientific visualization harness* permitted for
//! validating the Observatory backend contracts — NOT the production GLACIAL
//! frontend. It is driven entirely by **real** amplitude frames recorded from
//! the simulated statevector evolution (one frame per QAOA layer): each basis
//! state is a point on a sphere positioned by its bitstring, sized by its
//! probability, and hued by its relative phase. The page is standalone (no
//! external assets) with auto-rotation, drag-to-rotate, and a layer scrubber.

use serde::Serialize;

/// One animation frame: the amplitudes of the state after a QAOA layer.
#[derive(Debug, Clone, Serialize)]
pub struct VizFrame {
    /// Layer index (0 = initial superposition).
    pub layer: usize,
    /// Real amplitude parts (little-endian basis order).
    pub real: Vec<f64>,
    /// Imaginary amplitude parts.
    pub imag: Vec<f64>,
    /// Entanglement entropy (bits) of qubit 0 vs the rest at this frame.
    pub entropy_bits: f64,
    /// Hamiltonian expectation at this frame.
    pub expectation: f64,
}

/// Bundle of everything the harness needs.
#[derive(Debug, Clone, Serialize)]
pub struct VizData {
    /// Number of qubits.
    pub n_qubits: usize,
    /// Amplitude frames.
    pub frames: Vec<VizFrame>,
    /// Backend that produced the final cross-framework comparison.
    pub selected_backend: String,
    /// Operational backends discovered.
    pub backends: Vec<String>,
}

/// Renders the harness HTML with `data` embedded as JSON.
#[must_use]
pub fn render_html(data: &VizData) -> String {
    let json = serde_json::to_string(data).unwrap_or_else(|_| "{}".to_string());
    format!(
        r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>ATLAS Quantum Observatory — Q-sphere harness</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; background:#06080f; color:#dfe6f3; font:14px/1.5 ui-sans-serif,system-ui,sans-serif; }}
  header {{ padding:14px 18px; border-bottom:1px solid #1b2436; }}
  h1 {{ font-size:16px; margin:0 0 4px; letter-spacing:.3px; }}
  .sub {{ color:#8aa0c6; font-size:12px; }}
  #wrap {{ display:flex; flex-wrap:wrap; gap:16px; padding:16px 18px; }}
  canvas {{ background:radial-gradient(circle at 50% 40%,#0d1424,#06080f); border:1px solid #1b2436; border-radius:10px; touch-action:none; }}
  .panel {{ min-width:260px; flex:1; }}
  .stat {{ display:flex; justify-content:space-between; border-bottom:1px dashed #1b2436; padding:5px 0; }}
  .stat b {{ color:#bcd0f0; font-variant-numeric:tabular-nums; }}
  .controls {{ display:flex; align-items:center; gap:10px; margin:10px 0; }}
  input[type=range] {{ width:200px; }}
  .legend {{ margin-top:10px; height:12px; border-radius:6px;
    background:linear-gradient(90deg,hsl(0 80% 55%),hsl(60 80% 55%),hsl(120 80% 55%),hsl(180 80% 55%),hsl(240 80% 55%),hsl(300 80% 55%),hsl(360 80% 55%)); }}
  code {{ color:#9ad0ff; }}
</style>
</head>
<body>
<header>
  <h1>ATLAS Quantum Observatory — Q-sphere validation harness</h1>
  <div class="sub">Driven by real simulated statevector amplitudes · basis points sized by probability, hued by relative phase · drag to rotate</div>
</header>
<div id="wrap">
  <canvas id="qsphere" width="520" height="520"></canvas>
  <div class="panel">
    <div class="controls">
      <button id="play">⏸ pause</button>
      <label>layer <input type="range" id="layer" min="0" max="0" value="0"/></label>
      <span id="layerLabel"></span>
    </div>
    <div class="stat"><span>qubits</span><b id="nq"></b></div>
    <div class="stat"><span>frame entropy S(q0)</span><b id="ent"></b> bits</div>
    <div class="stat"><span>⟨H_C⟩</span><b id="exp"></b></div>
    <div class="stat"><span>selected backend</span><b id="sel"></b></div>
    <div class="stat"><span>operational backends</span><b id="be"></b></div>
    <div class="legend"></div>
    <div class="sub" style="margin-top:6px">phase: red 0 → cyan ±π</div>
  </div>
</div>
<script>
const DATA = {json};
const cv = document.getElementById('qsphere'), ctx = cv.getContext('2d');
const N = DATA.n_qubits, DIM = 1 << N;
document.getElementById('nq').textContent = N;
document.getElementById('sel').textContent = DATA.selected_backend;
document.getElementById('be').textContent = (DATA.backends||[]).join(', ');
const layerSlider = document.getElementById('layer');
layerSlider.max = Math.max(0, DATA.frames.length - 1);

// Map a basis index to a point on the unit sphere: polar angle from Hamming
// weight (|0..0> at north pole, |1..1> at south), azimuth from the integer.
function spherePoint(idx) {{
  let w = 0; for (let b=0;b<N;b++) w += (idx>>b)&1;
  const theta = N===0 ? 0 : Math.PI * (w / N);          // 0..pi
  const phi = DIM<=1 ? 0 : 2*Math.PI * (idx / DIM);     // 0..2pi
  return [Math.sin(theta)*Math.cos(phi), Math.sin(theta)*Math.sin(phi), Math.cos(theta)];
}}
const PTS = Array.from({{length:DIM}}, (_,i)=>spherePoint(i));

let rotX = -0.5, rotY = 0.6, playing = true, frame = 0, t0 = performance.now();

function rot(p) {{
  let [x,y,z] = p;
  let cy=Math.cos(rotY), sy=Math.sin(rotY);
  [x,z] = [x*cy - z*sy, x*sy + z*cy];
  let cx=Math.cos(rotX), sx=Math.sin(rotX);
  [y,z] = [y*cx - z*sx, y*sx + z*cx];
  return [x,y,z];
}}

function draw() {{
  const f = DATA.frames[frame] || {{real:[],imag:[]}};
  document.getElementById('ent').textContent = (f.entropy_bits??0).toFixed(4);
  document.getElementById('exp').textContent = (f.expectation??0).toFixed(4);
  document.getElementById('layerLabel').textContent = 'frame ' + frame + ' / ' + (DATA.frames.length-1);
  ctx.clearRect(0,0,cv.width,cv.height);
  const cxp = cv.width/2, cyp = cv.height/2, R = 200;
  // reference phase = phase of largest-magnitude amplitude
  let refIdx = 0, refMag = -1;
  for (let i=0;i<DIM;i++) {{ const m=(f.real[i]||0)**2+(f.imag[i]||0)**2; if(m>refMag){{refMag=m;refIdx=i;}} }}
  const refPhase = Math.atan2(f.imag[refIdx]||0, f.real[refIdx]||0);
  // wireframe sphere
  ctx.strokeStyle='#1b2436';
  for (let k=-2;k<=2;k++) {{ ctx.beginPath();
    for (let a=0;a<=64;a++){{ const ph=2*Math.PI*a/64; const p=rot([Math.cos(ph)*Math.cos(k*0.5),Math.sin(k*0.5),Math.sin(ph)*Math.cos(k*0.5)]);
      const sx=cxp+p[0]*R, sy=cyp-p[1]*R; a===0?ctx.moveTo(sx,sy):ctx.lineTo(sx,sy);}} ctx.stroke(); }}
  // basis points, painter-sorted by depth
  const order = Array.from({{length:DIM}},(_, i)=>i).map(i=>({{i,p:rot(PTS[i])}})).sort((a,b)=>a.p[2]-b.p[2]);
  for (const {{i,p}} of order) {{
    const re=f.real[i]||0, im=f.imag[i]||0, prob=re*re+im*im;
    if (prob < 1e-6) continue;
    let rel = Math.atan2(im,re) - refPhase;
    while(rel>Math.PI) rel-=2*Math.PI; while(rel<=-Math.PI) rel+=2*Math.PI;
    const hue = ((rel/Math.PI)*180 + 360) % 360;
    const sx=cxp+p[0]*R, sy=cyp-p[1]*R;
    const rad = 3 + 26*Math.sqrt(prob);
    const depth = (p[2]+1)/2;
    ctx.globalAlpha = 0.35 + 0.6*depth;
    ctx.fillStyle = `hsl(${{hue}} 85% ${{45+25*depth}}%)`;
    ctx.beginPath(); ctx.arc(sx,sy,rad,0,2*Math.PI); ctx.fill();
  }}
  ctx.globalAlpha = 1;
}}

function tick(now) {{
  if (playing) {{ rotY += 0.006;
    if (now - t0 > 900) {{ t0 = now; frame = (frame+1) % DATA.frames.length; layerSlider.value = frame; }} }}
  draw(); requestAnimationFrame(tick);
}}
layerSlider.addEventListener('input', e=>{{ frame = +e.target.value; }});
document.getElementById('play').addEventListener('click', e=>{{ playing=!playing; e.target.textContent = playing?'⏸ pause':'▶ play'; }});
let drag=false,px=0,py=0;
cv.addEventListener('pointerdown',e=>{{drag=true;px=e.clientX;py=e.clientY;}});
addEventListener('pointerup',()=>drag=false);
addEventListener('pointermove',e=>{{ if(!drag)return; rotY+=(e.clientX-px)*0.01; rotX+=(e.clientY-py)*0.01; px=e.clientX; py=e.clientY; }});
requestAnimationFrame(tick);
</script>
</body>
</html>
"##,
        json = json
    )
}
