"""Exact zero-temperature integrals for the model-convention power-law bath.

Avoids oscillatory frequency quadrature at long times. The OQuPy coupling is
alpha/2, giving the model spectrum J(w)=alpha*w**s*... . Finite-temperature
cases keep OQuPy's evaluator.
"""
from functools import lru_cache
import math
import numpy as np
import oqupy as oq


class ZeroTemperaturePowerLaw(oq.PowerLawSD):
    def correlation(self, tau, epsrel=None, subdiv_limit=None, matsubara=False):
        if matsubara:
            raise ValueError('Matsubara correlations require nonzero temperature')
        x = self.cutoff*np.asarray(tau)
        value = 2*self.alpha*math.gamma(self.zeta+1)*self.cutoff**2/(1+1j*x)**(self.zeta+1)
        return complex(value) if np.ndim(value) == 0 else value

    @lru_cache(maxsize=2048)
    def eta_function(self, tau, epsrel=None, subdiv_limit=None, matsubara=False):
        if matsubara:
            raise ValueError('Matsubara correlations require nonzero temperature')
        x = self.cutoff*float(tau)
        s = self.zeta
        if abs(x) < .01:
            # Integral of C(t): stable power series without subtracting its
            # equal linear terms at small t. coefficient_n=(s+1)_n/(n+2)!.
            term = total = .5+0j
            for n in range(12):
                term *= -(s+1+n)*1j*x/(n+3)
                total += term
            return 2*self.alpha*math.gamma(s+1)*x*x*total
        logz = np.log1p(1j*x)
        delta = s-1
        if abs(delta) < 1e-6:
            # Continuous Ohmic limit, including the first two corrections.
            gamma_e = 0.5772156649015328606
            base = logz-1j*x
            result = (base + delta*(-logz**2/2-gamma_e*base)
                      + delta**2*(logz**3/6+gamma_e*logz**2/2
                                  +(gamma_e**2/2+math.pi**2/12)*base))
            return complex(2*self.alpha*result)
        return complex(2*self.alpha*math.gamma(delta)*(-np.expm1(-delta*logz)-delta*1j*x))
