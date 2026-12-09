"""Latent-step models of the probabilistic pipeline (PROB-PLAN.md section 2.2) and their
checkpoint contract. Both models share one interface:

    model.dim          state dimension (n_pc + Nsp)
    model.n_eps        noise dimension per step
    model.n_geo        0, or the length of the run's geometry vector
    model(s, s_prev, eps, geo=None, z=None) -> s_next  s, s_prev (B, dim); eps (B, n_eps); geo (B, n_geo); z (B, n_slow)
    model.rollout(s_prev, s, H, M, gen=None, geo=None, eps_fn=None, detach_every=0) -> (B, M, H, dim)   members along a new axis
    model.init_slow(B, gen, device, dtype) -> z0 or None;  model.step_slow(z, gen) -> z_next   (manual stepping, e.g. the harness)

StochStep: one-pass stochastic residual step, s_{t+1} = s_t + sigma_inc * f(s_t, (s_t - s_{t-1})/sigma_inc,
[geo], eps, [z]) with i.i.d. per-step noise eps entering the input and every residual block through FiLM, and
optionally (n_slow > 0) a slow noise channel z: an Ornstein-Uhlenbeck state per member, z_{k+1} = a z_k +
sqrt(1 - a^2) xi_k, a = exp(-1 / tau_slow) (tau_slow in steps), z_0 ~ N(0, I), fed to the input layer. Why
(2026-10-10 00:4x, ensemble-collapse finding): with i.i.d. per-step noise the model randomizes the fast
dimensions but keeps the slow latent amplitude (the ~300-unit flux cycle) phase-locked across members; phase
diffusion would have to be built from per-step kicks accumulated over hundreds of steps, which no training
term sees through 32-step truncated backprop. A slow channel carries that accumulated randomness in a state
the step can read, so a long-horizon decorrelation term has a local gradient to act on. Older checkpoints load
with n_slow = 0 (unchanged behaviour); `widen_slow(state, n_slow, init_std)` pads a trained input layer with zero
(same function) or small random columns (see widen_slow: zero columns are a saddle and never get picked up).
LatentVAR: VAR(2) with Gaussian noise, the zero-training reference.

HNODEStep / HybridStep (HNODE-EXT-PLAN.md, branch vit-hnode-sde, 2026-10-12): the deterministic HNODE propagator
(gx_vit.HNODERHS inside HybridNODESolver, the paper's mixed finite-element scheme solved by damped Newton with implicit
differentiation) as a one-frame advance on the state itself (identity lift, one state per frame = the frame-scope case),
re-initialised at every step from the two frames (s_{t-1}, s_t) as the paper's second-order initial condition at t-1/2
(u = (s_{t-1} + s_t)/2, J = (s_t - s_{t-1})/h, one window of `cells` cells, cell 1 = frame t+1), so the step is
stateless like StochStep and the harness steps it the same way. HNODEStep is the drift alone (n_eps 0: eps ignored,
the deterministic pretrain, trained with --det; n_eps > 0 = option A, HNODE-SDE: the per-step noise eps enters N_theta as
extra key/value tokens next to the geometry (the HNODERHS z path), so it sits inside the right-hand side and is integrated
by the implicit solve over the window rather than added to the state); HybridStep adds StochStep's residual (option B of the plan):
    s_{t+1} = D(s_t, s_{t-1}, geo) + sigma_inc * f(s_t, v_t, geo, eps)        (D = the HNODE one-frame advance)
with the residual's output layer zero-initialised, so a hybrid step starts as the pure drift. The drift's parameters
can be frozen (B-frozen) or trained at a smaller learning rate (B-tuned); see script/latent_step.py --drift-lr-mult.

Checkpoints (torch.save of a dict): {"kind": "stoch_step" | "var" | "hnode_step" | "hybrid_step" | "hnode_ou", "model": <constructor kwargs>,
"state": state_dict, "pca": <pca dict, see latent_state.py>, "epoch": int, "args": dict, ...}.
`load_latent_model(path, device)` rebuilds the model and returns (model, pca, ckpt).
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn

from stellargx.latent_state import pca_from_torch_dict, pca_to_torch_dict


class _FiLMBlock(nn.Module):
    def __init__(self, width, hidden, n_eps):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.film = nn.Linear(n_eps, 2 * width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h, eps):
        gamma, beta = self.film(eps).chunk(2, dim=-1)
        return h + self.mlp(self.norm(h) * (1 + gamma) + beta)


class StochStep(nn.Module):
    def __init__(self, dim=18, n_eps=16, n_geo=0, width=256, hidden=512, depth=4, max_step=0.0, n_slow=0, tau_slow=100.0):
        super().__init__()
        self.dim, self.n_eps, self.n_geo = int(dim), int(n_eps), int(n_geo)
        self.n_slow, self.tau_slow = int(n_slow), float(tau_slow)  # slow OU noise channel (0: none)
        self.max_step = float(max_step)  # > 0: clamp the normalized increment to +-max_step
        self.inp = nn.Linear(2 * dim + n_geo + n_eps + self.n_slow, width)
        self.blocks = nn.ModuleList([_FiLMBlock(width, hidden, n_eps) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("sigma_inc", torch.ones(dim))

    @property
    def kwargs(self):
        kw = dict(dim=self.dim, n_eps=self.n_eps, n_geo=self.n_geo, width=self.inp.out_features,
                  hidden=self.blocks[0].mlp[0].out_features, depth=len(self.blocks), max_step=self.max_step)
        if self.n_slow:
            kw.update(n_slow=self.n_slow, tau_slow=self.tau_slow)
        return kw

    def init_slow(self, B, gen=None, device=None, dtype=torch.float32, zero=False):
        """Stationary start of the slow channel for B trajectories: z_0 ~ N(0, I) (zeros for the deterministic control),
        or None when the model has no slow channel."""
        if not self.n_slow:
            return None
        if zero:
            return torch.zeros(B, self.n_slow, device=device, dtype=dtype)
        return torch.randn(B, self.n_slow, generator=gen, device=device, dtype=dtype)

    def step_slow(self, z, gen=None, xi=None):
        """One OU step of the slow channel (None stays None); xi overrides the innovation (e.g. zeros)."""
        if z is None:
            return None
        a = math.exp(-1.0 / self.tau_slow)
        if xi is None:
            xi = torch.randn(z.shape, generator=gen, device=z.device, dtype=z.dtype)
        return a * z + math.sqrt(1.0 - a * a) * xi

    def residual(self, s, s_prev, eps, geo=None, z=None):
        """The increment sigma_inc * f(...) (state units) without the s + ; HybridStep adds it to the HNODE drift."""
        v = (s - s_prev) / self.sigma_inc
        parts = [s, v] + ([geo] if self.n_geo else []) + [eps]
        if self.n_slow:
            if z is None:
                raise ValueError("StochStep with a slow channel needs z (use rollout, or init_slow / step_slow)")
            parts.append(z)
        h = self.inp(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = blk(h, eps)
        d = self.out(self.norm(h))
        if self.max_step > 0:
            d = d.clamp(-self.max_step, self.max_step)
        return self.sigma_inc * d

    def forward(self, s, s_prev, eps, geo=None, z=None):
        return s + self.residual(s, s_prev, eps, geo, z)

    def rollout(self, s_prev, s, H, M, gen=None, geo=None, eps_fn=None, detach_every=0):
        """s_prev, s (B, dim) -> (B, M, H, dim): M members per start, H steps, i.i.d. noise per step.
        eps_fn(k, shape) optionally supplies the noise (e.g. zeros for the deterministic control).
        detach_every > 0: truncated backpropagation, the carried state is detached from the graph every that many
        steps (every output stays attached to the at most detach_every steps that produced it)."""
        B = s.shape[0]
        sp = s_prev.repeat_interleave(M, 0)
        sc = s.repeat_interleave(M, 0)
        g = geo.repeat_interleave(M, 0) if geo is not None else None
        n_slow = getattr(self, "n_slow", 0)
        z = self.init_slow(B * M, gen, s.device, s.dtype, zero=eps_fn is not None) if n_slow else None
        out = []
        for k in range(H):
            if eps_fn is not None:
                eps = eps_fn(k, (B * M, self.n_eps)).to(device=s.device, dtype=s.dtype)
            else:
                eps = torch.randn(B * M, self.n_eps, generator=gen, device=s.device, dtype=s.dtype)
            if n_slow:
                xi = eps_fn(k, (B * M, n_slow)).to(device=s.device, dtype=s.dtype) if eps_fn is not None else None
                z = self.step_slow(z, gen, xi)
                sn = self(sc, sp, eps, geo=g, z=z)
            else:
                sn = self(sc, sp, eps, geo=g)
            out.append(sn)
            sp, sc = sc, sn
            if detach_every > 0 and (k + 1) % detach_every == 0:
                sp, sc = sp.detach(), sc.detach()
        return torch.stack(out, 1).view(B, M, H, self.dim)


class HNODEDrift(nn.Module):
    """Deterministic HNODE one-frame advance on the state (identity lift): D(s_t, s_{t-1}, geo) -> s_{t+1}.

    N_theta = gx_vit.HNODERHS (CrossAttnTransformer of the HNODE checkout, float64; geometry as z_dim extra key/value
    tokens); the window solve is HybridNODESolver._timestep (damped Newton on the dense (dim * (2 cells + 3))^2 system,
    the final Newton step differentiable: implicit differentiation through the residual, the final Jacobian's own
    graph dropped (detach_final_jacobian: negligible at convergence, and it dominated memory at 128-step windows)).
    linear_solver "block" (-ae2 2026-11-08, for the no-PCA states of 258 / 514 numbers): the HNODE repo's block solver
    (HybridNODESolver linear_solver="block", HNODE_OVERVIEW.md "Large latent dimensions"): no dense Jacobian, A, A_inv or
    scatter indexers; the window's block lower-triangular system is solved slab by slab, same result to round-off.
    Stateless: every call rebuilds the paper's two-frame initial condition at t-1/2 and solves ONE window of `cells`
    cells of size dt; cell 0 reproduces frame t, cell 1 is frame t+1 (cells = 2 is the minimum). One solver per
    (device, batch size): the solver's scatter indexers are built per batch size, and the trainer alternates batch
    sizes (CRPS windows, stat rollouts, evaluation), so one solver would rebuild them (with a print) at every change.
    The solvers are not part of the state (rebuilt after .to() / deepcopy)."""

    def __init__(self, dim, n_geo=0, dt=0.1, cells=2, rhs_latent_dim=128, rhs_num_blocks=2, rhs_num_heads=4,
                 max_iters=20, tol=1e-8, detach_final_jacobian=True, n_eps=0, eps_init=0.3, linear_solver="dense"):
        super().__init__()
        from stellargx.gx_vit import HNODERHS  # the HNODE checkout is on sys.path once gx_vit is imported
        if cells < 2:
            raise ValueError("HNODEDrift needs at least 2 cells per window (cell 1 is frame t+1)")
        self.dim, self.n_geo, self.dt, self.cells = int(dim), int(n_geo), float(dt), int(cells)
        self.n_eps, self.eps_init = int(n_eps), float(eps_init)  # option A: noise inside the right-hand side
        self.max_iters, self.tol, self.detach_final_jacobian = int(max_iters), float(tol), bool(detach_final_jacobian)
        if linear_solver not in ("dense", "block"):
            raise ValueError(f"linear_solver must be 'dense' or 'block', got {linear_solver!r}")
        self.linear_solver = linear_solver
        self.rhs_kw = dict(rhs_latent_dim=int(rhs_latent_dim), rhs_num_blocks=int(rhs_num_blocks), rhs_num_heads=int(rhs_num_heads))
        z_dim = (self.n_geo + self.n_eps) or None  # geometry and noise enter N_theta as extra key/value tokens (HNODERHS z path)
        self.rhs = HNODERHS(problem_dim=self.dim, latent_dim=int(rhs_latent_dim), num_blocks=int(rhs_num_blocks),
                            num_heads=int(rhs_num_heads), activation=nn.Tanh(), z_dim=z_dim).double()
        if self.n_eps:  # the noise columns of the z embedding start small but non-zero (zero columns are a saddle, latent_models.widen_slow)
            with torch.no_grad():
                w = self.rhs.z_embedding.weight  # (z_dim * latent, z_dim)
                w[:, self.n_geo:] = self.eps_init * torch.randn_like(w[:, self.n_geo:])
        self._solvers = {}
        self.eta = None  # additive acceleration forcing (B, cells, dim) for the next solve (HNODEOUStep), None: none
        self.n_windows = 0  # windows solved since the last reset (diagnostics)
        self.n_unconverged = 0

    @property
    def kwargs(self):
        kw = dict(dim=self.dim, n_geo=self.n_geo, dt=self.dt, cells=self.cells, max_iters=self.max_iters, tol=self.tol,
                  detach_final_jacobian=self.detach_final_jacobian, **self.rhs_kw)
        if self.n_eps:
            kw.update(n_eps=self.n_eps, eps_init=self.eps_init)
        if self.linear_solver != "dense":  # dense checkpoints keep their kwargs as before
            kw.update(linear_solver=self.linear_solver)
        return kw

    def load_pretrained(self, state):
        """Load a drift state dict trained without the noise tokens (or with another z_dim): every matching tensor is
        copied, the z embedding (whose input width is n_geo + n_eps) keeps this module's initialisation when its
        shape differs. Returns the list of keys left at their initialisation."""
        own = self.state_dict()
        skipped = []
        for k, v in own.items():
            if k in state and tuple(state[k].shape) == tuple(v.shape):
                own[k] = state[k]
            else:
                skipped.append(k)
        self.load_state_dict(own)
        return skipped

    def __getstate__(self):  # deepcopy (the trainer's EMA copy) and pickling drop the per-device solvers
        return {**self.__dict__, "_solvers": {}}

    def _apply(self, fn):  # .to() / .cuda() / .double(): the solvers' internal tensors live on the old device
        self._solvers = {}
        return super()._apply(fn)

    def _solver(self, device, B):
        from stellargx.gx_vit import HybridNODESolver
        if next(self.rhs.parameters()).dtype != torch.float64:
            self.rhs.double()
        key = (str(device), int(B))
        if key not in self._solvers:
            s = HybridNODESolver(_ForcedRHS(self), delta_t=self.dt * self.cells, N_t=self.cells + 1, num_fields=self.dim,
                                 num_training_rollouts=1, max_iters=self.max_iters, tol=self.tol, verbose=False,
                                 backprop_type="matrix_free", use_manual_jacobian=True, use_sparse_solver=False,
                                 use_cpu_solver=False, linear_solver=self.linear_solver, device=device)
            s.store_last_jacobian = False
            s.detach_final_jacobian = self.detach_final_jacobian
            s.relative_tol = True  # tol x max(1, max|params|): an absolute 1e-10 was below the rounding floor of states ~5 (2026-10-12 13:3x)
            s.batch_size = int(B)
            if self.linear_solver == "dense":  # the block path never scatters into a dense matrix
                s._build_indexers(int(B))
            self._solvers[key] = s
        return self._solvers[key]

    def forward(self, s, s_prev, geo=None, eps=None):
        if torch.is_inference_mode_enabled():  # the vmap(jacrev) Jacobian is wrong under inference mode (gx_vit.HNODEPropagator)
            grad = torch.is_grad_enabled()
            with torch.inference_mode(False), torch.set_grad_enabled(grad):
                return self.forward(s.clone(), s_prev.clone(), None if geo is None else geo.clone(), None if eps is None else eps.clone())
        B = s.shape[0]
        u0 = (0.5 * (s + s_prev)).double()
        J0 = ((s - s_prev) / self.dt).double()
        parts = ([geo] if self.n_geo else []) + ([eps] if self.n_eps else [])
        if self.n_eps and eps is None:
            raise ValueError("HNODEDrift with noise tokens needs eps")
        z = torch.cat(parts, dim=-1).double() if parts else None
        sol = self._solver(s.device, B)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            try:
                params, _ = sol._timestep(J0, u0, z=z, use_cpu_solver=False)
            except torch.linalg.LinAlgError as e:  # -ae2 2026-10-25: the solver's GPU re-solve of its "good" elements can itself hit a
                print(f"HNODEDrift: {e}; this step again with the CPU solver", flush=True)  # singular J (dfxs4 H-a0 5760145); once on CPU
                params, _ = sol._timestep(J0, u0, z=z, use_cpu_solver=True)
        n_t = self.cells + 1
        p = params.reshape(B, self.dim, -1).transpose(-2, -1)  # (B, 2 n_t + 1, dim): J nodes, u cells, the two multipliers
        self.n_windows += 1
        return p[:, n_t + 1].to(s.dtype)  # cell 1 = frame t+1


class _ForcedRHS:
    """The solver's view of N_theta: f + drift.eta (jhtdb-gen sto_forcing.ForcedRHS). eta does not depend on the state,
    so the network's Jacobians are unchanged; with eta None it is N_theta itself."""

    def __init__(self, drift):
        self.drift = drift

    @property
    def dropout_rate(self):
        return self.drift.rhs.dropout_rate

    def __call__(self, J_hat, u_hat, z=None):
        jac, f = self.drift.rhs(J_hat, u_hat, z)
        eta = self.drift.eta
        return jac, (f if eta is None else f + eta.to(device=f.device, dtype=f.dtype))


class HNODEStep(nn.Module):
    """The HNODE drift alone with the latent-step contract (eps ignored, n_eps 0): the deterministic pretrain
    (script/latent_step.py --det --kind hnode_step) and the drift checkpoint of HybridStep (--drift-ckpt)."""

    def __init__(self, dim=18, n_geo=0, n_eps=0, drift=None):
        super().__init__()
        self.dim, self.n_eps, self.n_geo = int(dim), int(n_eps), int(n_geo)
        dk = dict(drift or {})
        dk.pop("n_eps", None)
        self.drift = HNODEDrift(self.dim, self.n_geo, n_eps=self.n_eps, **dk)

    @property
    def kwargs(self):
        dk = {k: v for k, v in self.drift.kwargs.items() if k not in ("dim", "n_geo")}
        return dict(dim=self.dim, n_geo=self.n_geo, n_eps=self.n_eps, drift=dk)

    def init_slow(self, B, gen=None, device=None, dtype=torch.float32, zero=False):
        return None

    def step_slow(self, z, gen=None, xi=None):
        return None

    def forward(self, s, s_prev, eps, geo=None, z=None):
        return self.drift(s, s_prev, geo, eps if self.n_eps else None)

    rollout = StochStep.rollout


class HybridStep(nn.Module):
    """Option B of HNODE-EXT-PLAN.md: s_{t+1} = D(s_t, s_{t-1}, geo) + r_theta(s_t, v_t, geo, eps), D the HNODE
    one-frame advance (HNODEDrift), r_theta StochStep's FiLM-noise residual (its output layer zero-initialised,
    so a fresh hybrid step is the pure drift). sigma_inc lives in the residual (`res.sigma_inc`)."""

    def __init__(self, dim=18, n_eps=16, n_geo=0, drift=None, res=None):
        super().__init__()
        self.dim, self.n_eps, self.n_geo = int(dim), int(n_eps), int(n_geo)
        dk = dict(drift or {})
        dk.pop("n_eps", None)  # the hybrid's drift is deterministic; the noise enters through the residual
        self.drift = HNODEDrift(self.dim, self.n_geo, **dk)
        self.res = StochStep(dim=self.dim, n_eps=self.n_eps, n_geo=self.n_geo, **(res or {}))

    @property
    def kwargs(self):
        dk = {k: v for k, v in self.drift.kwargs.items() if k not in ("dim", "n_geo")}
        rk = {k: v for k, v in self.res.kwargs.items() if k not in ("dim", "n_eps", "n_geo")}
        return dict(dim=self.dim, n_eps=self.n_eps, n_geo=self.n_geo, drift=dk, res=rk)

    @property
    def sigma_inc(self):
        return self.res.sigma_inc

    def init_slow(self, B, gen=None, device=None, dtype=torch.float32, zero=False):
        return self.res.init_slow(B, gen, device, dtype, zero)

    def step_slow(self, z, gen=None, xi=None):
        return self.res.step_slow(z, gen, xi)

    def parts(self, s, s_prev, eps, geo=None, z=None):
        """(drift increment D - s_t, residual increment) in state units: the per-dimension drift share (plan step 3)."""
        return self.drift(s, s_prev, geo) - s, self.res.residual(s, s_prev, eps, geo, z)

    def forward(self, s, s_prev, eps, geo=None, z=None):
        return self.drift(s, s_prev, geo) + self.res.residual(s, s_prev, eps, geo, z)

    rollout = StochStep.rollout


class LatentVAR(nn.Module):
    """s_{t+1} = c + A1 s_t + A2 s_{t-1} + L eps, eps ~ N(0, I). Fitted by latent_var.py."""

    def __init__(self, dim=18, n_geo=0):
        super().__init__()
        self.dim, self.n_eps, self.n_geo = int(dim), int(dim), int(n_geo)
        self.A1 = nn.Parameter(torch.zeros(dim, dim))
        self.A2 = nn.Parameter(torch.zeros(dim, dim))
        self.c = nn.Parameter(torch.zeros(dim))
        self.L = nn.Parameter(torch.eye(dim))  # noise Cholesky factor (lower triangular)
        if self.n_geo:  # linear geometry term (multi-run fits, card 2026-11-16 R1): + G geo
            self.G = nn.Parameter(torch.zeros(dim, self.n_geo))

    @property
    def kwargs(self):
        return dict(dim=self.dim, n_geo=self.n_geo)

    def forward(self, s, s_prev, eps, geo=None, z=None):
        out = self.c + s @ self.A1.T + s_prev @ self.A2.T + eps @ self.L.T
        if self.n_geo:
            out = out + geo @ self.G.T
        return out

    rollout = StochStep.rollout


class HNODEOUStep(nn.Module):
    """-hnode-ae3 (AE3-NOTE-hnode-ou.md from -ae2): the HNODE drift plus a learned per-dimension AR(1) (discretised OU)
    forcing on the acceleration, jhtdb-gen's stochastic HNODE (sto_forcing.OUForcing, EXP62 step 3c / EXP64) without
    Fourier pairs: one amplitude a and memory tau (frames) per state dimension. The unit AR(1) state rides on the slow
    channel of the rollout contract (init_slow / step_slow, z (B, dim)), eta = a sd_a z is added to N_theta's output in
    every cell of the step's window. sd_a (buffer) is the per-dimension std of the one-step acceleration of the training
    frames in the drift's time units; a is capped at amax (in sd_a), tau in [0.5, taumax] frames. n_eps 0."""

    def __init__(self, dim=18, n_geo=0, drift=None, init_a=0.1, tau=4.0, amax=1.0, taumax=64.0):
        super().__init__()
        self.dim, self.n_geo, self.n_eps, self.n_slow = int(dim), int(n_geo), 0, int(dim)
        dk = dict(drift or {})
        dk.pop("n_eps", None)
        self.drift = HNODEDrift(self.dim, self.n_geo, **dk)
        self.amax, self.taumax, self.init_a, self.tau0 = float(amax), float(taumax), float(init_a), float(tau)
        self.register_buffer("sd_a", torch.ones(self.dim))
        self.log_a = nn.Parameter(torch.full((self.dim,), math.log(init_a)))
        self.log_tau = nn.Parameter(torch.full((self.dim,), math.log(tau)))

    @property
    def kwargs(self):
        dk = {k: v for k, v in self.drift.kwargs.items() if k not in ("dim", "n_geo")}
        return dict(dim=self.dim, n_geo=self.n_geo, drift=dk, init_a=self.init_a, tau=self.tau0, amax=self.amax, taumax=self.taumax)

    def clamp_(self):
        with torch.no_grad():
            if self.amax > 0:
                self.log_a.clamp_(max=math.log(self.amax))
            self.log_tau.clamp_(math.log(0.5), math.log(self.taumax))

    def rho(self):
        return torch.exp(-torch.exp(-self.log_tau))

    def init_slow(self, B, gen=None, device=None, dtype=torch.float32, zero=False):
        if zero:
            return torch.zeros(B, self.dim, device=device, dtype=dtype)
        return torch.randn(B, self.dim, generator=gen, device=device, dtype=dtype)

    def step_slow(self, z, gen=None, xi=None):
        rho = self.rho().to(z.dtype)
        if xi is None:
            xi = torch.randn(z.shape, generator=gen, device=z.device, dtype=z.dtype)
        return rho * z + (1 - rho ** 2).clamp(min=0).sqrt() * xi

    def forward(self, s, s_prev, eps, geo=None, z=None):
        if z is None:
            raise ValueError("HNODEOUStep needs z (use rollout, or init_slow / step_slow)")
        eta = (self.log_a.exp() * self.sd_a).to(z.dtype) * z  # (B, dim), constant over the window's cells
        self.drift.eta = eta.unsqueeze(1).expand(-1, self.drift.cells, -1)
        try:
            return self.drift(s, s_prev, geo)
        finally:
            self.drift.eta = None

    def summary(self):
        with torch.no_grad():
            a, t = self.log_a.exp(), self.log_tau.exp()
            return (f"ou a/sd_a median {a.median().item():.3f} [{a.min().item():.3f}, {a.max().item():.3f}] (cap {self.amax:g}, "
                    f"{int((a >= self.amax * 0.999).sum())} at cap) tau median {t.median().item():.2f} [{t.min().item():.2f}, {t.max().item():.2f}] frames")

    rollout = StochStep.rollout


KINDS = {"stoch_step": StochStep, "var": LatentVAR, "hnode_step": HNODEStep, "hybrid_step": HybridStep, "hnode_ou": HNODEOUStep}


def gamma_column(bounds_file, run_paths, mu=None, sd=None):
    """-hnode-ae3 step-5 option 2 (user 2026-10-31 "both"): each run's stage-2 growth rate gamma from a stage-bounds file
    (config/stages/bounds-c3-all.json, entries keyed by "run" = <reference dir>/<run>), z-scored with (mu, sd) (default: over
    the file's runs that have one), as an extra conditioning column after the geometry. A run without a gamma (not
    four-stage) gets 0, the mean; a run missing from the file is an error. Returns (column (len(run_paths),), mu, sd)."""
    import json
    by = {v["run"]: v.get("gamma") for v in json.load(open(bounds_file)).values()}
    g = np.array([x for x in by.values() if x is not None], np.float64)
    mu = float(g.mean()) if mu is None else float(mu)
    sd = float(g.std()) if sd is None else float(sd)
    col = []
    for p in run_paths:
        key = "/".join(os.path.normpath(str(p)).split("/")[-2:])
        if key not in by:
            raise KeyError(f"{bounds_file}: no entry for {key}")
        col.append(0.0 if by[key] is None else (by[key] - mu) / sd)
    return np.asarray(col, np.float32), mu, sd


def insert_geo_column(ck, dim):
    """Widen a stoch_step checkpoint's input layer by one zero-weight conditioning column at the end of the geometry block
    (inputs [s, v, geo, eps, ...]), so the widened model starts as the old one; n_geo + 1 in ck["model"]. In place."""
    if ck["kind"] != "stoch_step":
        raise SystemExit(f"insert_geo_column: kind {ck['kind']} (stoch_step only)")
    col = 2 * dim + int(ck["model"]["n_geo"])
    for key in ("state", "raw_state"):
        st = ck.get(key)
        if st is not None:
            w = st["inp.weight"]
            st["inp.weight"] = torch.cat([w[:, :col], w.new_zeros(w.shape[0], 1), w[:, col:]], 1)
    ck["model"] = dict(ck["model"], n_geo=int(ck["model"]["n_geo"]) + 1)
    return ck


def save_latent_model(path, model, kind, pca, epoch=0, args=None, **extra):
    torch.save({"kind": kind, "model": model.kwargs, "state": model.state_dict(), "pca": pca_to_torch_dict(pca),
                "epoch": int(epoch), "args": dict(args or {}), **extra}, path + ".tmp")
    os.replace(path + ".tmp", path)  # atomic: a job killed mid-save keeps the previous checkpoint


def load_latent_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = KINDS[ck["kind"]](**ck["model"])
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    return model, pca_from_torch_dict(ck["pca"]), ck


def widen_slow(state, n_slow, init_std=0.0, gen=None):
    """Pad a StochStep state dict trained without a slow channel with n_slow input columns: zeros (init_std 0, the same
    function) or N(0, init_std^2). Why the option (2026-10-10 02:5x): with zero columns the channel is never picked up,
    the columns stayed at RMS 0.001 after 26 epochs (the trained eps columns: 0.066). At zero coupling the trajectory
    does not depend on z, and a small linear response to an independent zero-mean z changes the member correlation only
    at second order, so the expected gradient on the columns is zero: a saddle. A finite random start (init_std ~ 0.03,
    half the eps columns' RMS) puts the coupling where the terms can act on it."""
    out = dict(state)
    w = state["inp.weight"]
    cols = torch.zeros(w.shape[0], n_slow, dtype=w.dtype)
    if init_std > 0:
        cols = init_std * torch.randn(w.shape[0], n_slow, generator=gen, dtype=w.dtype)
    out["inp.weight"] = torch.cat([w, cols], 1)
    return out


def members_to_numpy(traj):
    """(B, M, H, dim) tensor -> float32 numpy."""
    return np.asarray(traj.detach().cpu().numpy(), np.float32)
