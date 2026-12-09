r"""
Corner plots with default gravitational-wave related labels.

Importing this module registers gravitational-wave-specific LaTeX
labels (and units) in ``cogwheel.plotting.DEFAULT_LATEX_LABELS``, so
they are used by all corner plots. To register additional labels for
the session, update that dict, e.g.::

    plotting.DEFAULT_LATEX_LABELS.update(
        {'mchirp': (r'$\mathcal{M}$', r'M$_\odot$')})

``CornerPlot`` and ``MultiCornerPlot`` are re-exported from
``cogwheel.plotting`` for backward compatibility.
"""
from cogwheel import plotting
from cogwheel.plotting import CornerPlot, MultiCornerPlot

__all__ = ['CornerPlot', 'MultiCornerPlot']

_LABELS = {
    # Mass
    'mchirp': (r'$\mathcal{M}^{\rm det}$', r'M$_\odot$'),
    'lnq': r'$\ln q$',
    'q': r'$q$',
    'eta': r'$\eta$',
    'm1': (r'$m_1^{\rm det}$', r'M$_\odot$'),
    'm2': (r'$m_2^{\rm det}$', r'M$_\odot$'),
    'mtot': (r'$M_{\rm tot}^{\rm det}$', r'M$_\odot$'),
    'm1_source': (r'$m_1^{\rm src}$', r'M$_\odot$'),
    'm2_source': (r'$m_2^{\rm src}$', r'M$_\odot$'),
    'mtot_source': (r'$M_{\rm tot}^{\rm src}$', r'M$_\odot$'),
    'mchirp_source': (r'$\mathcal{M}^{\rm src}$', r'M$_\odot$'),
    'l1': r'$\Lambda_1$',
    'l2': r'$\Lambda_2$',
    'mu1': r'$\mu_1$',
    'mu2': r'$\mu_2$',
    # Spin
    'chieff': r'$\chi_{\rm eff}$',
    'cumchidiff': r'$C_{\rm diff}$',
    's1phi_hat': r'$\hat{\phi}_{s1}$',
    's2phi_hat': r'$\hat{\phi}_{s2}$',
    'cums1r_s1z': r'$C_1^\perp$',
    'cums2r_s2z': r'$C_2^\perp$',
    'cums1z': r'$C_1^z$',
    'cums2z': r'$C_2^z$',
    's1x': r'$s_{1x}$',
    's1y': r'$s_{1y}$',
    's1z': r'$s_{1z}$',
    's2x': r'$s_{2x}$',
    's2y': r'$s_{2y}$',
    's2z': r'$s_{2z}$',
    's1x_n': r'$s_{1x}^N$',
    's1y_n': r'$s_{1y}^N$',
    's2x_n': r'$s_{2x}^N$',
    's2y_n': r'$s_{2y}^N$',
    's1': r'$|s_1|$',
    's2': r'$|s_2|$',
    's1theta': r'$\theta_{s1}$',
    's2theta': r'$\theta_{s2}$',
    's1r': r'$s_1^\perp$',
    's2r': r'$s_2^\perp$',
    's1phi': r'$\phi_{s1}$',
    's2phi': r'$\phi_{s2}$',
    'chip': r'$\chi_\mathrm{p}$',
    # Distance
    'd_hat': (r'$\hat{d}$',
              r'$\frac{\rm{Mpc}}{M_{\odot}^{5/6}}$'),
    'd_luminosity': (r'$d_L$', 'Mpc'),
    'z': r'$z$',
    # Orientation
    'phi_linfree': r'$\phi_{\rm LF}$',
    'phi_ref': r'$\phi_{\rm ref}$',
    'phi_ref_hat': r'$\hat{\phi}_{\rm ref}$',
    'psi_hat': r'$\hat{\psi}$',
    'psi': r'$\psi$',
    'cosiota': r'$\cos \iota$',
    'iota': r'$\iota$',
    'thetaJN': r'$\theta_{JN}$',
    'costheta_jn': r'$\cos \theta_{JN}$',
    'phi_jl': r'$\phi_{JL}$',
    'phi_jl_hat': r'$\hat\phi_{JL}$',
    'phi12': r'$\phi_{12}$',
    # Location
    'costhetanet': r'$\cos \theta_{\rm net}$',
    'phinet_hat': r'$\hat{\phi}_{\rm net}$',
    'ra': r'$\alpha$',
    'dec': r'$\delta$',
    'thetanet': r'$\theta_{\rm net}$',
    'phinet': r'$\phi_{\rm net}$',
    # Time
    't_refdet': (r'$t_{\rm ref\,det}$', 's'),
    'tc': (r'$t_c$', 's'),
    't_geocenter': (r'$t_{\rm ⴲ}$', 's'),
    't_linfree': (r'$t_{\rm LF}$', 's'),
    # Likelihood
    'lnl': r'$\ln \mathcal{L}$',
    'lnl_H': r'$\ln \mathcal{L}_H$',
    'lnl_L': r'$\ln \mathcal{L}_L$',
    'lnl_V': r'$\ln \mathcal{L}_V$',
    'lnl_marginalized': r'$\ln \overline{\mathcal{L}}$',
    'h_h': r'$\langle h | h \rangle$',
    'n_effective': r'$n_{\rm eff}$'
    }

plotting.DEFAULT_LATEX_LABELS.update(_LABELS)
