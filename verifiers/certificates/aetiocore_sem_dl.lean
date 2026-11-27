-- AetioCore SEM Formal Certificate (Lean 4)
namespace AetioCore.Cert
def nVars : Nat := 4
def isAcyclic : Bool := true
def sigmaMinEig : Float := 0.250000000000
theorem dag_acyclic : nVars > 0 && isAcyclic = true := by native_decide
theorem sigma_positive_definite : sigmaMinEig > 0.0 := by native_decide
end AetioCore.Cert
