"""Re-run both official MicHack3 baselines. Optional dependency: scipy."""
from pathlib import Path
import zipfile,tempfile
from reliable_sem.benchmark import run
D=Path(__file__).parent
def main():
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(D/'processed.zip') as z:
            for name in z.namelist():
                if '..' in name or not name.startswith('processed/'):raise ValueError(name)
            z.extractall(folder)
        for method in ['otsu','fitted']:
            run(Path(folder)/'processed',D/'starter_results'/method,method=method,upgrade_fraction=.5,seed=17,abstain=True)
if __name__=='__main__':main()
