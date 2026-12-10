import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'STIXGeneral', 'text.color': '#16213A', 'savefig.transparent': True})
EQ = {'eq_F': r'$\mathcal{F}=\frac{3}{4}J_\Sigma|\tilde\nabla n|^2-h\,n_z+\left[\,r+h\,n_z\right]|\varphi|^2+\frac{3}{4}T\,|\tilde\nabla\varphi|^2+\frac{u}{2}|\varphi|^4+\Sigma\,\hat z_\perp\!\cdot\varphi$',
      'eq_levels': r'$P^*=P_{s0}+\frac{V^2}{s\,E_q},\qquad V\propto d^{\,3},\quad E_q\propto d^{\,2}$',
      'eq_mass': r'$m(r)=3P+\gamma h\,n_z(r)$',
      'eq_onset': r'$P^*=\frac{d^{\,2}}{3}F(h/d^2)\approx 0.18\,d^{\,2}$',
      'eq_P': r'$P=J_{AB}J_{BC}-J_{CA}(J_{AB}+J_{BC})$',
      'eq_topo': r'$\sum_i w_i=2Q$'}
for k, s in EQ.items():
    fig = plt.figure(figsize=(0.1, 0.1)); fig.text(0, 0, s, fontsize=34); fig.savefig(k + '.png', dpi=200, bbox_inches='tight', pad_inches=0.04, transparent=True); plt.close(fig)
from PIL import Image
for k in EQ: print(k, Image.open(k + '.png').size)
