"""Run EDA in the current virtualenv, without installing a global kernel."""
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

root = Path(__file__).resolve().parents[1]
for folder in ['matplotlib', 'ipython', 'jupyter-runtime']:
    (root / '.cache' / folder).mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(root / '.cache/matplotlib')
os.environ['IPYTHONDIR'] = str(root / '.cache/ipython')
os.environ['JUPYTER_RUNTIME_DIR'] = str(root / '.cache/jupyter-runtime')
os.environ['JUPYTER_PATH'] = str(Path(sys.prefix) / 'share/jupyter')
notebook = nbformat.read(root / 'EDA.ipynb', as_version=4)
manager = KernelManager(kernel_name='python3')
manager.kernel_spec.argv[0] = sys.executable
client = NotebookClient(notebook, km=manager, timeout=180, allow_errors=False,
                        resources={'metadata': {'path': str(root)}})
client.execute()
nbformat.write(notebook, root / 'EDA.ipynb')
errors = [output for cell in notebook.cells if cell.cell_type == 'code'
          for output in cell.outputs if output.output_type == 'error']
assert not errors
print('Executed code cells:', sum(c.cell_type == 'code' for c in notebook.cells), '| errors:', len(errors))
