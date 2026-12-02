#!/usr/bin/env julia
"""One immutable UniformTEMPO.jl trajectory calculation.

The controller still carries OQuPy-compatible `(n_steps, memory_steps,
epsrel)` tuples so the convergence state machine and reports remain identical.
Only `n_steps` and `epsrel` are numerical inputs here. UniformTEMPO constructs
one uniform process tensor with `auto_nc=true`; `memory_steps` is validated but
is intentionally not mapped to a finite memory chain.
"""

using LinearAlgebra
using NPZ
using SpecialFunctions: gamma, zeta
using UniformTEMPO

BLAS.set_num_threads(1)

length(ARGS) == 11 || error(
    "usage: unitempo_trial.jl OUTPUT d alpha s omega0 omega_c temperature " *
    "n_steps legacy_memory_steps epsrel t_end"
)

output = abspath(ARGS[1])
d = parse(Int, ARGS[2])
alpha = parse(Float64, ARGS[3])
s = parse(Float64, ARGS[4])
omega0 = parse(Float64, ARGS[5])
omega_c = parse(Float64, ARGS[6])
temperature = parse(Float64, ARGS[7])
n_steps = parse(Int, ARGS[8])
legacy_memory_steps = parse(Int, ARGS[9])
epsrel = parse(Float64, ARGS[10])
t_end = parse(Float64, ARGS[11])

d >= 2 || error("system dimension must be at least two")
all(isfinite, (alpha, s, omega0, omega_c, temperature, epsrel, t_end)) ||
    error("all physical and computational parameters must be finite")
all(>(0), (alpha, s, omega0, omega_c, epsrel, t_end)) ||
    error("alpha, s, omega0, omega_c, epsrel and t_end must be positive")
temperature >= 0 || error("temperature must be nonnegative")
n_steps >= 2 || error("n_steps must be at least two")
1 <= legacy_memory_steps <= n_steps || error("invalid legacy memory_steps")
epsrel < 1 || error("epsrel must be below one")

function oscillator_arrays(dimension::Int, frequency::Float64)
    a = zeros(ComplexF64, dimension, dimension)
    for level in 1:(dimension - 1)
        a[level, level + 1] = sqrt(level)
    end
    rho0 = zeros(ComplexF64, dimension, dimension)
    rho0[1, 1] = 1
    return frequency * a' * a, a + a', rho0
end

"""Exponential power-law bath correlation in the OQuPy model convention."""
function power_law_bcf(alpha::Float64, exponent::Float64,
                       cutoff::Float64, temperature::Float64)
    power = exponent + 1
    inverse_cutoff = inv(cutoff)
    prefactor = alpha * gamma(power) * cutoff^(1 - exponent)
    if iszero(temperature)
        return t -> prefactor / (inverse_cutoff + im * t)^power
    end
    beta = inv(temperature)
    thermal_scale = prefactor / beta^power
    return function (t)
        vacuum = prefactor / (inverse_cutoff + im * t)^power
        q_minus = 1 + (inverse_cutoff - im * t) / beta
        q_plus = 1 + (inverse_cutoff + im * t) / beta
        return vacuum + thermal_scale * (zeta(power, q_minus) + zeta(power, q_plus))
    end
end

h_sys, coupling, rho0 = oscillator_arrays(d, omega0)
bcf = power_law_bcf(alpha, s, omega_c, temperature)
dt = t_end / n_steps

# This is the sole backend change relative to tempo_pilot_12: one bath and one
# coupling operator are compressed into a uniform PT-MPO. The process tensor is
# independent of t_end and its internal auto_nc is not legacy tcut/dt.
pt = uniTEMPO(coupling, dt, bcf, epsrel; auto_nc=true)
states = evolve(pt, rho0, n_steps; h_s=h_sys)
length(states) == n_steps + 1 || error("UniformTEMPO returned the wrong trajectory length")

times = collect(range(0.0, t_end; length=n_steps + 1))
rho = Array{ComplexF64}(undef, n_steps + 1, d, d)
for index in eachindex(states)
    size(states[index]) == (d, d) || error("UniformTEMPO returned an invalid state shape")
    rho[index, :, :] = states[index]
end
all(isfinite, times) || error("nonfinite trajectory times")
all(value -> isfinite(real(value)) && isfinite(imag(value)), rho) ||
    error("nonfinite trajectory states")

mkpath(dirname(output))
temporary = output * ".tmp." * string(getpid())
try
    npzwrite(temporary, Dict("times" => times, "rho" => rho))
    mv(temporary, output; force=true)
finally
    isfile(temporary) && rm(temporary)
end
