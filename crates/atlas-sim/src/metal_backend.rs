//! M9.1 §3.1 — Apple Metal GPU statevector execution (single precision).
//!
//! This module implements **actual GPU compute execution** of the ATLAS circuit
//! IR on Apple Metal, satisfying the [`crate::precision`] Complex32 contract. It
//! is the operational counterpart to the CPU `execute_complex32` reference: the
//! same gate kernels, expressed as MSL compute shaders, dispatched on the GPU.
//!
//! Precision is **single (f32 / `float2`)** — Metal shading has no native f64.
//! Per directive, CPU `Complex32` is *not* GPU acceleration; this module is. GPU
//! results are validated against the preserved **Complex64 CPU reference** within
//! the single-precision tolerance by [`crate::dispatch`] and the tests below.
//!
//! The module is compiled only on macOS (`cfg(target_os = "macos")`); on other
//! targets Metal is not a dependency and this path does not exist, so Linux
//! ARM64 builds remain portable.

#![allow(unsafe_code)] // FFI read-back from Metal shared buffers only.

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};
use num_complex::Complex;

use atlas_quantum::{Circuit, Gate};

type C32 = Complex<f32>;

/// MSL source: complex-arithmetic statevector kernels mirroring the CPU f32
/// kernels in [`crate::precision`]. Amplitudes are `float2` = (re, im).
const KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

struct Gate1q { uint q; uint pad; float2 u00; float2 u01; float2 u10; float2 u11; };
struct Gate2  { uint a; uint b; };
struct GateCp { uint a; uint b; float2 phase; };
struct GateRzz{ uint a; uint b; float2 same; float2 diff; };

// Single-qubit 2x2 unitary. Dispatched over dim/2 pairs (target bit == 0).
kernel void apply_1q(device float2* amp [[buffer(0)]],
                     constant Gate1q& g [[buffer(1)]],
                     uint tid [[thread_position_in_grid]]) {
    uint step = 1u << g.q;
    uint low  = tid & (step - 1u);
    uint high = (tid >> g.q) << (g.q + 1u);
    uint i = high | low;
    uint j = i | step;
    float2 a = amp[i];
    float2 b = amp[j];
    amp[i] = cmul(g.u00, a) + cmul(g.u01, b);
    amp[j] = cmul(g.u10, a) + cmul(g.u11, b);
}

// Controlled-X. Dispatched over dim/2 pairs (target bit == 0); control bit is
// identical for both members of a pair, so each pair is handled exactly once.
kernel void apply_cx(device float2* amp [[buffer(0)]],
                     constant Gate2& g [[buffer(1)]],
                     uint tid [[thread_position_in_grid]]) {
    uint tstep = 1u << g.b;
    uint low  = tid & (tstep - 1u);
    uint high = (tid >> g.b) << (g.b + 1u);
    uint i = high | low;
    uint j = i | tstep;
    if (i & (1u << g.a)) {
        float2 t = amp[i]; amp[i] = amp[j]; amp[j] = t;
    }
}

// Controlled-Z. Dispatched over all dim indices (each independent).
kernel void apply_cz(device float2* amp [[buffer(0)]],
                     constant Gate2& g [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    if ((i & (1u << g.a)) && (i & (1u << g.b))) amp[i] = -amp[i];
}

// Controlled-phase diag(1,1,1,e^{iλ}). Dispatched over all dim indices.
kernel void apply_cp(device float2* amp [[buffer(0)]],
                     constant GateCp& g [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    if ((i & (1u << g.a)) && (i & (1u << g.b))) amp[i] = cmul(amp[i], g.phase);
}

// ZZ rotation e^{-iθ Z⊗Z/2}. Dispatched over all dim indices.
kernel void apply_rzz(device float2* amp [[buffer(0)]],
                      constant GateRzz& g [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    bool b0 = (i & (1u << g.a)) != 0;
    bool b1 = (i & (1u << g.b)) != 0;
    amp[i] = cmul(amp[i], (b0 == b1) ? g.same : g.diff);
}
"#;

// `#[repr(C)]` layouts matching the MSL structs byte-for-byte (float2 is
// 8-byte aligned, hence the explicit pad in `Gate1qParams`).
#[repr(C)]
struct Gate1qParams {
    q: u32,
    pad: u32,
    u: [f32; 8], // u00.re,u00.im, u01.re,u01.im, u10..., u11...
}
#[repr(C)]
struct Gate2Params {
    a: u32,
    b: u32,
}
#[repr(C)]
struct GateCpParams {
    a: u32,
    b: u32,
    phase: [f32; 2],
}
#[repr(C)]
struct GateRzzParams {
    a: u32,
    b: u32,
    same: [f32; 2],
    diff: [f32; 2],
}

/// A Metal GPU statevector simulator with compiled gate pipelines.
pub struct MetalSimulator {
    device: Device,
    queue: CommandQueue,
    p_1q: ComputePipelineState,
    p_cx: ComputePipelineState,
    p_cz: ComputePipelineState,
    p_cp: ComputePipelineState,
    p_rzz: ComputePipelineState,
}

impl MetalSimulator {
    /// Creates a simulator on the system default Metal device, compiling the
    /// gate kernels. Returns `None` if no Metal device is available.
    #[must_use]
    pub fn new() -> Option<Self> {
        let device = Device::system_default()?;
        let queue = device.new_command_queue();
        let lib = device
            .new_library_with_source(KERNELS, &CompileOptions::new())
            .ok()?;
        let pipeline = |name: &str| -> Option<ComputePipelineState> {
            let f = lib.get_function(name, None).ok()?;
            device.new_compute_pipeline_state_with_function(&f).ok()
        };
        Some(Self {
            p_1q: pipeline("apply_1q")?,
            p_cx: pipeline("apply_cx")?,
            p_cz: pipeline("apply_cz")?,
            p_cp: pipeline("apply_cp")?,
            p_rzz: pipeline("apply_rzz")?,
            device,
            queue,
        })
    }

    /// The discovered Metal device name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    fn shared_buffer<T>(&self, data: &[T]) -> Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const std::ffi::c_void,
            std::mem::size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn dispatch(
        &self,
        pipeline: &ComputePipelineState,
        amp: &Buffer,
        params: &Buffer,
        threads: u64,
    ) {
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(amp), 0);
        enc.set_buffer(1, Some(params), 0);
        let tg = pipeline
            .max_total_threads_per_threadgroup()
            .min(threads)
            .max(1);
        enc.dispatch_threads(MTLSize::new(threads, 1, 1), MTLSize::new(tg, 1, 1));
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }

    /// Executes `circuit` on the GPU in single precision and returns the f32
    /// amplitudes (little-endian basis ordering, matching the CPU kernels).
    ///
    /// # Errors
    /// Returns an error string if the circuit contains a gate the Metal backend
    /// does not implement.
    pub fn execute(&self, circuit: &Circuit) -> Result<Vec<C32>, String> {
        let dim = 1usize << circuit.n_qubits;
        let mut init = vec![C32::new(0.0, 0.0); dim];
        init[0] = C32::new(1.0, 0.0);
        // Upload as interleaved f32 (re, im) == float2.
        let flat: Vec<f32> = init.iter().flat_map(|z| [z.re, z.im]).collect();
        let amp = self.shared_buffer(&flat);
        let half = (dim / 2).max(1) as u64;
        let full = dim as u64;

        for g in &circuit.gates {
            if let Some((q, m)) = g.single_qubit_matrix() {
                let params = Gate1qParams {
                    q: q as u32,
                    pad: 0,
                    u: [
                        m[0].re as f32,
                        m[0].im as f32,
                        m[1].re as f32,
                        m[1].im as f32,
                        m[2].re as f32,
                        m[2].im as f32,
                        m[3].re as f32,
                        m[3].im as f32,
                    ],
                };
                self.dispatch(
                    &self.p_1q,
                    &amp,
                    &self.shared_buffer(std::slice::from_ref(&params)),
                    half,
                );
                continue;
            }
            match *g {
                Gate::Cx { control, target } => {
                    let p = Gate2Params {
                        a: control as u32,
                        b: target as u32,
                    };
                    self.dispatch(
                        &self.p_cx,
                        &amp,
                        &self.shared_buffer(std::slice::from_ref(&p)),
                        half,
                    );
                }
                Gate::Cz { q0, q1 } => {
                    let p = Gate2Params {
                        a: q0 as u32,
                        b: q1 as u32,
                    };
                    self.dispatch(
                        &self.p_cz,
                        &amp,
                        &self.shared_buffer(std::slice::from_ref(&p)),
                        full,
                    );
                }
                Gate::Cp {
                    control,
                    target,
                    lambda,
                } => {
                    let p = GateCpParams {
                        a: control as u32,
                        b: target as u32,
                        phase: [(lambda as f32).cos(), (lambda as f32).sin()],
                    };
                    self.dispatch(
                        &self.p_cp,
                        &amp,
                        &self.shared_buffer(std::slice::from_ref(&p)),
                        full,
                    );
                }
                Gate::Rzz { q0, q1, theta } => {
                    let half_angle = theta as f32 / 2.0;
                    let p = GateRzzParams {
                        a: q0 as u32,
                        b: q1 as u32,
                        same: [half_angle.cos(), -half_angle.sin()],
                        diff: [half_angle.cos(), half_angle.sin()],
                    };
                    self.dispatch(
                        &self.p_rzz,
                        &amp,
                        &self.shared_buffer(std::slice::from_ref(&p)),
                        full,
                    );
                }
                ref other => return Err(format!("Metal backend: unsupported gate {other:?}")),
            }
        }

        // Read back from shared memory.
        let ptr = amp.contents() as *const f32;
        let flat_out = unsafe { std::slice::from_raw_parts(ptr, dim * 2) };
        Ok(flat_out
            .chunks_exact(2)
            .map(|c| C32::new(c[0], c[1]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_quantum::StateVector;

    fn bell_plus_rot(n: usize) -> Circuit {
        let mut c = Circuit::new(n);
        for q in 0..n {
            c.push(Gate::H { q }).unwrap();
        }
        for q in 0..n.saturating_sub(1) {
            c.push(Gate::Cx {
                control: q,
                target: q + 1,
            })
            .unwrap();
        }
        for q in 0..n {
            let nb = (q + 1) % n;
            if nb != q {
                c.push(Gate::Rzz {
                    q0: q,
                    q1: nb,
                    theta: 0.37,
                })
                .unwrap();
            }
            c.push(Gate::Rx { q, theta: 0.9 }).unwrap();
            let fb = (q + 2) % n;
            if fb != q {
                c.push(Gate::Cz { q0: q, q1: fb }).unwrap();
            }
        }
        c
    }

    #[test]
    fn metal_device_is_available_on_this_host() {
        // This host is an Apple Silicon Mac with Metal; the GPU backend must come up.
        let sim = MetalSimulator::new();
        assert!(sim.is_some(), "expected a Metal device on macOS test host");
        assert!(!sim.unwrap().device_name().is_empty());
    }

    #[test]
    fn metal_gpu_matches_f64_cpu_reference_within_f32_tolerance() {
        let Some(sim) = MetalSimulator::new() else {
            return; // no device → skip (never fabricate a pass)
        };
        for n in [1usize, 2, 4, 6, 8] {
            let circuit = bell_plus_rot(n);
            let gpu = sim.execute(&circuit).expect("gpu exec");
            let cpu = StateVector::execute(&circuit).expect("f64 reference");

            // Fidelity |<f64|gpu_f32>|^2 and amplitude error.
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            let mut max_amp = 0.0f64;
            for (r, g) in cpu.amps.iter().zip(gpu.iter()) {
                let gf = atlas_core::Complex64::new(g.re as f64, g.im as f64);
                re += r.re * gf.re + r.im * gf.im;
                im += r.re * gf.im - r.im * gf.re;
                max_amp = max_amp.max((r - gf).norm());
            }
            let fidelity = re * re + im * im;
            assert!(fidelity > 1.0 - 1e-4, "n={n} GPU fidelity {fidelity}");
            assert!(max_amp < 1e-3, "n={n} GPU max amp error {max_amp}");
        }
    }

    #[test]
    fn metal_gpu_matches_cpu_complex32_closely() {
        let Some(sim) = MetalSimulator::new() else {
            return;
        };
        let circuit = bell_plus_rot(6);
        let gpu = sim.execute(&circuit).expect("gpu exec");
        let cpu32 = crate::precision::execute_complex32(&circuit);
        // Same single-precision kernels → agree to tight f32 tolerance.
        let mut max = 0.0f32;
        for (g, c) in gpu.iter().zip(cpu32.iter()) {
            max = max.max((g - c).norm());
        }
        assert!(max < 1e-4, "GPU vs CPU-f32 max amp error {max}");
    }
}
