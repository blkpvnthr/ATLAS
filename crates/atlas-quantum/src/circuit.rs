//! Quantum circuit representation: an ordered list of gates over `n` qubits.

use atlas_core::{AtlasError, Result};
use serde::{Deserialize, Serialize};

use crate::gate::Gate;

/// A quantum circuit: a fixed qubit count and an ordered gate list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Circuit {
    /// Number of qubits.
    pub n_qubits: usize,
    /// Gates applied left-to-right.
    pub gates: Vec<Gate>,
}

impl Circuit {
    /// Creates an empty circuit over `n_qubits`.
    #[must_use]
    pub fn new(n_qubits: usize) -> Self {
        Self {
            n_qubits,
            gates: Vec::new(),
        }
    }

    /// Appends a gate, validating qubit indices.
    ///
    /// # Errors
    /// [`AtlasError::IndexOutOfRange`] if any qubit index is `>= n_qubits`;
    /// [`AtlasError::InvalidArgument`] if a two-qubit gate names the same qubit
    /// twice.
    pub fn push(&mut self, gate: Gate) -> Result<&mut Self> {
        let qs = gate.qubits();
        for &q in &qs {
            if q >= self.n_qubits {
                return Err(AtlasError::IndexOutOfRange {
                    index: q,
                    num: self.n_qubits,
                });
            }
        }
        if qs.len() == 2 && qs[0] == qs[1] {
            return Err(AtlasError::InvalidArgument(format!(
                "two-qubit gate {gate:?} references the same qubit twice"
            )));
        }
        self.gates.push(gate);
        Ok(self)
    }

    /// Number of gates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.gates.len()
    }

    /// Whether the circuit has no gates.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.gates.is_empty()
    }

    /// A simple depth estimate: the number of gate "layers" where a layer holds
    /// gates acting on disjoint qubits. This is a greedy lower-bound-ish metric
    /// used for resource reporting, not an optimal scheduling.
    #[must_use]
    pub fn depth(&self) -> usize {
        let mut qubit_layer = vec![0usize; self.n_qubits];
        let mut max_layer = 0;
        for g in &self.gates {
            let qs = g.qubits();
            let layer = qs.iter().map(|&q| qubit_layer[q]).max().unwrap_or(0) + 1;
            for &q in &qs {
                qubit_layer[q] = layer;
            }
            max_layer = max_layer.max(layer);
        }
        max_layer
    }
}
