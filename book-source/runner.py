"""Runs a project script; every plt.show() saves the current figure instead of opening a window."""
import sys, os, runpy, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle  # applies the book look
import matplotlib.pyplot as plt

script, name = sys.argv[1], sys.argv[2]
for f in os.listdir('.'):
    if f.startswith(name + '_fig'):
        os.remove(f)
counter = {'n': 0}
def _show(*a, **k):
    for num in plt.get_fignums():
        counter['n'] += 1
        fig = plt.figure(num)
        for a in fig.axes:
            if a.images: a.grid(False)
        fig.savefig(f"{name}_fig{counter['n']}.pdf")
    plt.close('all')
plt.show = _show
runpy.run_path(script, run_name='__main__')
