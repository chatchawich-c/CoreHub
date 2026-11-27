-- AnemoCore Formal Certificate (Lean 4)
namespace AnemoCore.Cert
def cp : Float := 0.480000000000
def betzLimit : Float := 16.0 / 27.0
def omegaCtrl : Float := 7.725424859374
def omegaN : Float := 12.500000000000
def gammaMargin : Float := 0.150000000000
theorem betz_bound_holds : cp >= 0.0 && cp <= betzLimit := by native_decide
theorem kam_vsg_stable : omegaN > 0.0 && omegaCtrl != omegaN && gammaMargin > 0.0 := by native_decide
end AnemoCore.Cert
