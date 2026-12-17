"""Physics-informed hybrid model of dengue transmission (host SEIRS + Aedes SEI).

Physics (fixed, from the literature):
  temperature-dependent Aedes aegypti traits - biting rate a(T), mosquito->human
  transmission probability b(T), human->mosquito probability c(T), parasite (virus)
  development rate PDR(T) = 1/EIP, adult lifespan lf(T) - thermal-performance fits of
  Mordecai et al. 2017, PLoS Negl Trop Dis 11(4):e0005568 (Aedes aegypti, Table 1/S1).
  Host intrinsic incubation 1/sigma_h ~ 5.9 d, infectious period 1/gamma ~ 5 d.

Machine-learned component:
  mosquito-to-human ratio m(t) = m0_city * exp( g_NN(lagged climate) + u_city(t) )
  -> the network learns how temperature, humidity and rainfall drive vector abundance,
  which has no reliable closed-form law. u_city(t) is a smooth monthly random walk that
  absorbs slow changes not explained by climate (serotype turnover, vector control,
  behaviour); its prior keeps it small and smooth so climate explains what it can.

Indoor microclimate buffering:
  Aedes aegypti rests and breeds mainly indoors, where temperature is warmer and less
  variable than at weather stations. Traits are evaluated at
      T_eff = Tbar_city + kappa * (T_outdoor - Tbar_city) + delta,
  with kappa in (0, 1) (damping of outdoor fluctuations) and delta (indoor warming) learned.

Heterogeneous mixing:
  new human infections = lambda_h * S_h^alpha (alpha >= 1). A city is not well mixed;
  alpha > 1 is the standard phenomenological correction that damps unrealistically
  explosive epidemics (e.g. Liu, Hethcote & Levin 1987; Finkenstadt & Grenfell 2000).

Observation model:
  weekly notified cases ~ NegBin(mean = rho_city * new human infections, size k_city)

The ODE is solved inside the computational graph (RK4), so the physics is a hard
constraint ("universal differential equation" flavour of physics-informed ML); all
parameters are fitted by gradient descent on the likelihood + priors.
"""
import math

import torch
import torch.nn as nn

# Mordecai et al. 2017 Aedes aegypti trait fits: Briere c*T*(T-T0)*sqrt(Tm-T), quadratic -c*(T-T0)*(T-Tm)
AEDES = dict(a=(2.02e-4, 13.35, 40.08), b=(8.49e-4, 17.05, 35.83), c=(4.91e-4, 12.22, 37.46),
             pdr=(6.56e-5, 10.68, 45.90), lf=(1.48e-1, 9.16, 37.73))


def briere(T, c, T0, Tm):
    v = c * T * (T - T0) * torch.sqrt(torch.clamp(Tm - T, min=0.0))
    return torch.where((T > T0) & (T < Tm), v, torch.zeros_like(T))


def quadratic(T, c, T0, Tm):
    v = -c * (T - T0) * (T - Tm)
    return torch.where((T > T0) & (T < Tm), v, torch.zeros_like(T))


def aedes_traits(T):
    """Per-day trait values for temperature T (deg C). Small floors keep the ODE well defined."""
    a = briere(T, *AEDES["a"]).clamp(min=1e-3)
    b = briere(T, *AEDES["b"]).clamp(min=1e-3)
    c = briere(T, *AEDES["c"]).clamp(min=1e-3)
    pdr = briere(T, *AEDES["pdr"]).clamp(min=1e-3)
    lf = quadratic(T, *AEDES["lf"]).clamp(min=2.0)
    return dict(a=a, b=b, c=c, pdr=pdr, mu_v=1.0 / lf)


def r0_thermal(T, m=1.0, gamma=0.2):
    """Ross-Macdonald R0 (one full human->mosquito->human generation) at temperature T."""
    t = aedes_traits(T)
    return (t["a"] * t["b"] * m / t["mu_v"]) * (t["pdr"] / (t["pdr"] + t["mu_v"])) * (t["a"] * t["c"] / gamma)


def nb_nll(y, mu, k):
    """Negative-binomial negative log-likelihood (mean mu, size k), elementwise."""
    mu = mu.clamp(min=1e-6)
    return -(torch.lgamma(y + k) - torch.lgamma(k) - torch.lgamma(y + 1)
             + k * torch.log(k / (k + mu)) + y * torch.log(mu / (k + mu)))


class DenguePIML(nn.Module):
    def __init__(self, n_cities, n_weeks, n_feat, hidden=16, steps_per_week=2,
                 rho_prior=0.10, rho_prior_sd=0.75, omega_prior_days=730.0,
                 knot_weeks=4, rw_sd=0.15,
                 sigma_h=1 / 5.9, gamma=1 / 5.0, mu_h=1 / (70 * 365),
                 use_nn=True, microclimate=True, thermal=True, mixing=True):
        """The last four switches turn model components off for the ablation study:
        use_nn=False      no neural network (climate effect on mosquito density = 0)
        microclimate=False  traits evaluated at outdoor temperature (kappa = 1, delta = 0)
        thermal=False     traits held at each city's mean temperature (no temperature physics)
        mixing=False      homogeneous mixing (alpha = 1)"""
        super().__init__()
        self.use_nn, self.microclimate, self.thermal, self.mixing = use_nn, microclimate, thermal, mixing
        self.spw = steps_per_week
        self.sigma_h, self.gamma, self.mu_h = sigma_h, gamma, mu_h
        self.rho_prior, self.rho_prior_sd = rho_prior, rho_prior_sd
        self.omega_prior = 1.0 / omega_prior_days
        self.rw_sd = rw_sd
        # linear interpolation from monthly knots to weeks
        K = n_weeks // knot_weeks + 2
        pos = torch.arange(n_weeks, dtype=torch.float32) / knot_weeks
        lo = pos.floor().long()
        frac = pos - lo
        M = torch.zeros(n_weeks, K)
        M[torch.arange(n_weeks), lo] = 1 - frac
        M[torch.arange(n_weeks), lo + 1] += frac
        self.register_buffer("knot_matrix", M)

        self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        C = n_cities
        self.log_m0 = nn.Parameter(torch.zeros(C))
        self.rw = nn.Parameter(torch.zeros(C, K))                       # residual log-transmission
        self.log_alpha_m1 = nn.Parameter(torch.tensor(math.log(0.5)))  # alpha = 1 + exp(.)
        self.logit_kappa = nn.Parameter(torch.tensor(0.0))               # kappa = sigmoid(.)
        self.delta = nn.Parameter(torch.tensor(1.5))                     # indoor warming, deg C
        self.logit_rho = nn.Parameter(torch.full((C,), math.log(rho_prior / (1 - rho_prior))))
        self.log_k = nn.Parameter(torch.full((C,), math.log(5.0)))
        self.log_omega = nn.Parameter(torch.tensor(math.log(self.omega_prior)))
        self.log_import = nn.Parameter(torch.full((C,), math.log(1e-7)))   # external FOI, per day
        self.init_logits = nn.Parameter(torch.tensor([-9.0, -9.0, 0.0, -9.0, -9.0]).repeat(C, 1))

    # ------------------------------------------------------------------ helpers
    @property
    def rho(self):
        return torch.sigmoid(self.logit_rho)

    @property
    def k(self):
        return torch.exp(self.log_k)

    @property
    def omega(self):
        return torch.exp(self.log_omega)

    @property
    def alpha(self):
        if not self.mixing:
            return torch.tensor(1.0)
        return 1.0 + torch.exp(self.log_alpha_m1)

    @property
    def kappa(self):
        if not self.microclimate:
            return torch.tensor(1.0)
        return torch.sigmoid(self.logit_kappa)

    @property
    def delta_eff(self):
        return self.delta if self.microclimate else torch.tensor(0.0)

    def effective_temp(self, temp, temp_ref):
        if not self.thermal:               # no temperature physics: constant traits per city
            return (temp_ref[:, None] + self.delta_eff).expand_as(temp)
        return temp_ref[:, None] + self.kappa * (temp - temp_ref[:, None]) + self.delta_eff

    def residual(self, n_weeks):
        return self.rw @ self.knot_matrix[:n_weeks].T            # [C, W]

    def climate_effect(self, X):
        if not self.use_nn:
            return torch.zeros(X.shape[:-1])
        g = self.net(X).squeeze(-1)
        return 4.0 * torch.tanh(g / 4.0)                     # bounded log-multiplier

    def log_m(self, X, season_idx=None):
        """season_idx is unused (kept for backward compatibility)."""
        W = X.shape[1]
        return self.log_m0[:, None] + self.climate_effect(X) + self.residual(W)

    def _init_state(self):
        e_h, i_h, r_logit, e_v, i_v = self.init_logits.unbind(-1)
        Eh, Ih = torch.exp(e_h), torch.exp(i_h)
        Rh = torch.sigmoid(r_logit) * (1 - Eh - Ih)
        Sh = 1 - Eh - Ih - Rh
        Ev, Iv = torch.exp(e_v), torch.exp(i_v)
        Sv = 1 - Ev - Iv
        return torch.stack([Sh, Eh, Ih, Rh, Sv, Ev, Iv, torch.zeros_like(Sh)], -1)   # [C, 8]

    # state order: 0 Sh, 1 Eh, 2 Ih, 3 Rh, 4 Sv, 5 Ev, 6 Iv, 7 cumulative onsets
    def _linear_system(self, tr):
        """Week-specific linear part of the ODE, ds/dt = A s + const + nonlinear infection terms.
        Built for all weeks at once so the time loop only does a batched mat-vec."""
        Cn, W = tr["a"].shape
        sh, g, mh, om = self.sigma_h, self.gamma, self.mu_h, self.omega
        muv, pdr = tr["mu_v"], tr["pdr"]
        A = torch.zeros(W, Cn, 8, 8)
        A[:, :, 0, 0] = -mh
        A[:, :, 0, 3] = om
        A[:, :, 1, 1] = -(sh + mh)
        A[:, :, 2, 1] = sh
        A[:, :, 2, 2] = -(g + mh)
        A[:, :, 3, 2] = g
        A[:, :, 3, 3] = -(om + mh)
        A[:, :, 4, 4] = -muv.T
        A[:, :, 5, 5] = -(pdr + muv).T
        A[:, :, 6, 5] = pdr.T
        A[:, :, 6, 6] = -muv.T
        A[:, :, 7, 1] = sh
        const = torch.zeros(W, Cn, 8)
        const[:, :, 0] = mh
        const[:, :, 4] = muv.T
        return A, const

    # ------------------------------------------------------------------ forward
    def forward(self, X, temp, season_idx, n_weeks=None, temp_ref=None):
        """Simulate. Returns dict with weekly incidence (fraction of population), m, Rt, states.
        temp_ref: [C] city reference (training-mean) temperature; defaults to the series mean."""
        W = X.shape[1] if n_weeks is None else n_weeks
        if temp_ref is None:
            temp_ref = temp.mean(1)
        T_eff = self.effective_temp(temp[:, :W], temp_ref)
        tr = aedes_traits(T_eff)
        logm = self.log_m(X[:, :W], season_idx[:W])
        m = torch.exp(logm)
        imp = torch.exp(self.log_import)
        A, const = self._linear_system(tr)
        coef_h = (tr["a"] * tr["b"] * m).T              # [W, C] mosquito->human
        coef_v = (tr["a"] * tr["c"]).T                  # [W, C] human->mosquito
        e_h = torch.tensor([-1., 1, 0, 0, 0, 0, 0, 0])
        e_v = torch.tensor([0., 0, 0, 0, -1, 1, 0, 0])
        h = 7.0 / self.spw
        alpha = self.alpha
        s = self._init_state()
        inc, Sh_t, Sv_t = [], [], []
        for w in range(W):
            Aw, cw, ch, cv = A[w], const[w], coef_h[w], coef_v[w]

            def deriv(x):
                lin = torch.bmm(Aw, x.unsqueeze(-1)).squeeze(-1) + cw
                inf_h = (ch * x[:, 6] + imp) * x[:, 0].clamp(min=1e-10) ** alpha
                inf_v = cv * x[:, 2] * x[:, 4]
                return lin + inf_h[:, None] * e_h + inf_v[:, None] * e_v

            c0 = s[:, 7]
            for _ in range(self.spw):
                k1 = deriv(s)
                k2 = deriv(s + 0.5 * h * k1)
                k3 = deriv(s + 0.5 * h * k2)
                k4 = deriv(s + h * k3)
                s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                s = torch.cat([s[:, :7].clamp(min=0.0, max=1.0), s[:, 7:]], 1)
            inc.append((s[:, 7] - c0).clamp(min=0.0))
            Sh_t.append(s[:, 0])
            Sv_t.append(s[:, 4])
        inc = torch.stack(inc, 1)
        Sh_t, Sv_t = torch.stack(Sh_t, 1), torch.stack(Sv_t, 1)
        R0 = (tr["a"] * tr["b"] * m / tr["mu_v"]) * (tr["pdr"] / (tr["pdr"] + tr["mu_v"])) \
            * (tr["a"] * tr["c"] / self.gamma)
        return dict(inc=inc, m=m, logm=logm, R0=R0, Rt=R0 * Sh_t.clamp(min=1e-10) ** alpha * Sv_t, Sh=Sh_t,
                    T_eff=T_eff)

    # ------------------------------------------------------------------ objective
    def loss(self, T, mask, smooth=1.0):
        """mask: [C, W] bool of weeks whose observations enter the likelihood."""
        W = int(mask.any(0).nonzero().max()) + 1
        out = self.forward(T["X"], T["temp"], T["season_idx"], n_weeks=W, temp_ref=T.get("temp_ref"))
        mu = self.rho[:, None] * out["inc"] * T["pop"][:, None]
        y = T["y"][:, :W]
        mk = mask[:, :W] & ~torch.isnan(y)
        nll = nb_nll(torch.nan_to_num(y), mu, self.k[:, None])[mk].sum()
        n = mk.sum().clamp(min=1)
        g = self.climate_effect(T["X"][:, :W])
        rough = ((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum()
        rw = self.rw
        prior = 0.5 * ((rw[:, 1:] - rw[:, :-1]) / self.rw_sd).pow(2).sum() \
            + 0.5 * (rw[:, 0] / 1.0).pow(2).sum() \
            + 0.5 * ((self.logit_rho - math.log(self.rho_prior / (1 - self.rho_prior))) / self.rho_prior_sd).pow(2).sum() \
            + 0.5 * ((self.log_k - math.log(10.0)) / 1.0).pow(2).sum() \
            + 0.5 * ((self.log_omega - math.log(self.omega_prior)) / 0.5) ** 2 \
            + 0.5 * ((self.log_import - math.log(1e-7)) / 2.0).pow(2).sum() \
            + 0.5 * (self.log_alpha_m1 / 1.0) ** 2 \
            + 0.5 * ((self.delta - 1.5) / 1.5) ** 2 + 0.5 * (self.logit_kappa / 1.5) ** 2
        total = (nll + smooth * rough + prior) / n
        return total, dict(nll=(nll / n).item(), out=out, mu=mu)


def fit(model, T, mask, epochs=1500, lr=0.03, verbose=200, weight_decay=1e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    hist = []
    for ep in range(epochs):
        opt.zero_grad()
        L, info = model.loss(T, mask)
        L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        hist.append(L.item())
        if verbose and (ep % verbose == 0 or ep == epochs - 1):
            print(f"  epoch {ep:5d}  loss {L.item():.4f}  nll/obs {info['nll']:.4f}  "
                  f"rho {model.rho.mean().item():.3f}  1/omega {1 / model.omega.item():.0f} d  alpha {model.alpha.item():.2f}  "
                  f"kappa {model.kappa.item():.2f}  delta {model.delta.item():.1f}")
    return hist
