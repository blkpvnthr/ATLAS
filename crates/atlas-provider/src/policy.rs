//! §5 — Fail-closed external execution (financial) policy.
//!
//! ATLAS enforces a strict **$0.00 external execution budget** by default.
//! Execution is authorized only when its financial cost can be **established as
//! zero**; anything billable, physical, cloud, or of unknown cost is **rejected**
//! (fail-closed). There is never a silent fallback to a billable provider.

use serde::{Deserialize, Serialize};

/// How a backend/provider is funded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostClass {
    /// Runs locally at no external cost (local simulators, classical methods).
    LocalFree,
    /// Confirmed **free** external allocation (e.g. a granted research quota).
    ConfirmedFreeAllocation,
    /// Billable / metered external service.
    Billable,
    /// Cost cannot be established (treated as billable by the fail-closed rule).
    Unknown,
}

/// Whether an execution is simulated or on physical hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionKind {
    /// Local or cloud simulation.
    Simulation,
    /// Physical quantum hardware.
    Physical,
    /// Cloud-hosted simulation (not local).
    CloudSimulation,
}

/// A cost descriptor for a requested execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionCost {
    /// Cost class.
    pub class: CostClass,
    /// Estimated USD cost (0.0 for free; `None` if not establishable).
    pub estimated_usd: Option<f64>,
    /// Execution kind.
    pub kind: ExecutionKind,
    /// Whether this is local (in-process or local subprocess).
    pub local: bool,
}

impl ExecutionCost {
    /// A local, free, simulated execution (the only kind authorized by default).
    #[must_use]
    pub fn local_simulation() -> Self {
        Self {
            class: CostClass::LocalFree,
            estimated_usd: Some(0.0),
            kind: ExecutionKind::Simulation,
            local: true,
        }
    }
}

/// The fail-closed cost policy (defaults match §5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CostPolicy {
    /// Maximum external execution budget in USD (default 0.00).
    pub max_budget_usd: f64,
    /// Allow billable execution (default false).
    pub allow_paid: bool,
    /// Allow physical quantum execution (default false — requires explicit auth).
    pub allow_physical: bool,
    /// Allow cloud simulation (default false).
    pub allow_cloud_simulation: bool,
    /// Allow automatic billing authorization (default false).
    pub allow_auto_billing: bool,
}

impl Default for CostPolicy {
    fn default() -> Self {
        Self {
            max_budget_usd: 0.0,
            allow_paid: false,
            allow_physical: false,
            allow_cloud_simulation: false,
            allow_auto_billing: false,
        }
    }
}

/// Why an execution was rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PolicyRejection {
    /// Cost could not be established as zero.
    UnestablishedCost,
    /// Billable execution is disabled.
    PaidDisabled,
    /// Physical execution is disabled / unauthorized.
    PhysicalDisabled,
    /// Cloud simulation is disabled.
    CloudDisabled,
    /// Estimated cost exceeds the budget.
    OverBudget,
}

impl std::fmt::Display for PolicyRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            PolicyRejection::UnestablishedCost => {
                "cost could not be established as zero (fail-closed)"
            }
            PolicyRejection::PaidDisabled => "billable execution is disabled (max budget $0.00)",
            PolicyRejection::PhysicalDisabled => {
                "physical quantum execution is disabled (requires explicit authorization)"
            }
            PolicyRejection::CloudDisabled => "cloud simulation is disabled",
            PolicyRejection::OverBudget => "estimated cost exceeds the external budget",
        };
        write!(f, "{s}")
    }
}

impl CostPolicy {
    /// Authorizes an execution, or returns the reason it is rejected.
    ///
    /// Fail-closed: `Unknown` cost and any non-zero/billable/physical/cloud
    /// execution is rejected unless explicitly enabled.
    ///
    /// # Errors
    /// A [`PolicyRejection`] when the execution is not permitted.
    pub fn authorize(&self, cost: &ExecutionCost) -> Result<(), PolicyRejection> {
        // Physical hardware requires explicit allowance regardless of cost.
        if cost.kind == ExecutionKind::Physical && !self.allow_physical {
            return Err(PolicyRejection::PhysicalDisabled);
        }
        if cost.kind == ExecutionKind::CloudSimulation && !self.allow_cloud_simulation {
            return Err(PolicyRejection::CloudDisabled);
        }
        match cost.class {
            CostClass::LocalFree => Ok(()),
            CostClass::ConfirmedFreeAllocation => {
                // Free allocation: allowed only if its cost is a confirmed 0.0.
                match cost.estimated_usd {
                    Some(c) if c <= self.max_budget_usd => Ok(()),
                    Some(_) => Err(PolicyRejection::OverBudget),
                    None => Err(PolicyRejection::UnestablishedCost),
                }
            }
            CostClass::Billable => {
                if !self.allow_paid {
                    return Err(PolicyRejection::PaidDisabled);
                }
                match cost.estimated_usd {
                    Some(c) if c <= self.max_budget_usd => Ok(()),
                    Some(_) => Err(PolicyRejection::OverBudget),
                    None => Err(PolicyRejection::UnestablishedCost),
                }
            }
            CostClass::Unknown => Err(PolicyRejection::UnestablishedCost),
        }
    }

    /// Convenience: is this execution authorized?
    #[must_use]
    pub fn is_authorized(&self, cost: &ExecutionCost) -> bool {
        self.authorize(cost).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_is_zero_budget_fail_closed() {
        let p = CostPolicy::default();
        assert_eq!(p.max_budget_usd, 0.0);
        assert!(
            !p.allow_paid
                && !p.allow_physical
                && !p.allow_cloud_simulation
                && !p.allow_auto_billing
        );
    }

    #[test]
    fn local_simulation_is_authorized() {
        let p = CostPolicy::default();
        assert!(p.is_authorized(&ExecutionCost::local_simulation()));
    }

    #[test]
    fn billable_is_rejected_by_default() {
        let p = CostPolicy::default();
        let cost = ExecutionCost {
            class: CostClass::Billable,
            estimated_usd: Some(1.50),
            kind: ExecutionKind::Simulation,
            local: false,
        };
        assert_eq!(p.authorize(&cost), Err(PolicyRejection::PaidDisabled));
    }

    #[test]
    fn unknown_cost_is_rejected_fail_closed() {
        let p = CostPolicy::default();
        let cost = ExecutionCost {
            class: CostClass::Unknown,
            estimated_usd: None,
            kind: ExecutionKind::Simulation,
            local: false,
        };
        assert_eq!(p.authorize(&cost), Err(PolicyRejection::UnestablishedCost));
    }

    #[test]
    fn physical_is_rejected_even_when_free() {
        let p = CostPolicy::default();
        let cost = ExecutionCost {
            class: CostClass::ConfirmedFreeAllocation,
            estimated_usd: Some(0.0),
            kind: ExecutionKind::Physical,
            local: false,
        };
        assert_eq!(p.authorize(&cost), Err(PolicyRejection::PhysicalDisabled));
    }

    #[test]
    fn confirmed_free_allocation_simulation_is_allowed() {
        let p = CostPolicy::default();
        let cost = ExecutionCost {
            class: CostClass::ConfirmedFreeAllocation,
            estimated_usd: Some(0.0),
            kind: ExecutionKind::Simulation,
            local: false,
        };
        assert!(p.is_authorized(&cost));
    }

    #[test]
    fn physical_allowed_only_with_explicit_opt_in_and_zero_cost() {
        // Even with explicit physical authorization, non-zero cost stays rejected
        // under the $0 budget.
        let p = CostPolicy {
            allow_physical: true,
            ..Default::default()
        };
        let free = ExecutionCost {
            class: CostClass::ConfirmedFreeAllocation,
            estimated_usd: Some(0.0),
            kind: ExecutionKind::Physical,
            local: false,
        };
        assert!(p.is_authorized(&free));
        let paid = ExecutionCost {
            class: CostClass::Billable,
            estimated_usd: Some(5.0),
            kind: ExecutionKind::Physical,
            local: false,
        };
        assert!(!p.is_authorized(&paid));
    }
}
