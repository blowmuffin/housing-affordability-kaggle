"""Run heavy cv.py / nbr.py jobs as a private Kaggle GPU kernel.
python kjob.py make SLUG jobs.txt [pip-spec]   -> ../kaggle_jobs/SLUG/{run.py,kernel-metadata.json} (pip-spec: install
    first, internet on, e.g. tabpfn==9.2.0); then
    python -m kaggle kernels push -p ../kaggle_jobs/SLUG --accelerator NvidiaTeslaT4
python kjob.py fetch SLUG           -> downloads the kernel output, copies oof/*.npy + scores lines into ../oof
jobs.txt: one job per line, e.g.  nbr.py n_x '{"epochs":250}'   or   cv.py m_x base,rel '{"model":"mlp"}'"""
import sys, json, shlex, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER, COMP = 'ayushkasare', 'predicting-housing-affordability-in-the-u-s'

RUN = r'''import os, sys, glob, shutil, subprocess, time
FILES, JOBS, PIP = %r, %r, %r
if PIP: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + PIP.split(), check=True)
try:  # optional Kaggle Secret attached in the kernel editor (Add-ons > Secrets): TabPFN >= 2.5 weights need it
    from kaggle_secrets import UserSecretsClient; os.environ['TABPFN_TOKEN'] = UserSecretsClient().get_secret('TABPFN_TOKEN')
except Exception: pass
W = '/kaggle/working/hp'
for d in ('src', 'data', 'oof'): os.makedirs(f'{W}/{d}', exist_ok=True)
for n, s in FILES.items(): open(f'{W}/src/{n}', 'w', encoding='utf-8').write(s)
for f in ('train.csv', 'test.csv', 'sample_submission.csv'):
    shutil.copy(glob.glob(f'/kaggle/input/**/{f}', recursive=True)[0], f'{W}/data/{f}')
env = dict(os.environ, HP_ROOT=W, PYTHONIOENCODING='utf-8')
print('cuda:', subprocess.run([sys.executable, '-c', 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")'], capture_output=True, text=True).stdout, flush=True)
for j in JOBS:
    t = time.time()
    r = subprocess.run([sys.executable, '-W', 'ignore'] + j, cwd=f'{W}/src', env=env, capture_output=True, text=True)
    print(j[1], 'rc', r.returncode, f'{time.time() - t:.0f}s', (r.stdout.strip().splitlines() or [''])[-1][:200], flush=True)
    if r.returncode: print(r.stderr[-2000:], flush=True)
shutil.rmtree(f'{W}/data'); shutil.rmtree(f'{W}/src')  # output = oof only (no competition data re-shared)
'''


def make(slug, jobfile, pip=''):
    """pip: optional packages to install first (e.g. 'tabpfn==9.2.0'); turns kernel internet on."""
    jobs = [shlex.split(l) for l in open(jobfile, encoding='utf-8') if l.strip() and not l.startswith('#')]
    assert all(j[0] in ('nbr.py', 'cv.py') and len(j) >= 3 for j in jobs), 'bad job line'
    files = {p.name: p.read_text(encoding='utf-8') for p in (ROOT / 'src').glob('*.py') if p.name != 'kjob.py'}
    d = ROOT / 'kaggle_jobs' / slug; d.mkdir(parents=True, exist_ok=True)
    (d / 'run.py').write_text(RUN % (files, jobs, pip), encoding='utf-8')
    meta = dict(id=f'{USER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=True, enable_internet=bool(pip), competition_sources=[COMP],
                dataset_sources=[], kernel_sources=[])
    (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print(f'{d}: {len(jobs)} jobs')


def fetch(slug):
    out = ROOT / 'kaggle_jobs' / slug / 'out'
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    subprocess.run([sys.executable, '-m', 'kaggle', 'kernels', 'output', f'{USER}/{slug}', '-p', str(out)], check=True)
    npy = list(out.rglob('*.npy'))
    for f in npy: shutil.copy(f, ROOT / 'oof' / f.name)
    lines = [l for s in out.rglob('scores.tsv') for l in open(s, encoding='utf-8')]
    open(ROOT / 'oof/scores.tsv', 'a', encoding='utf-8').writelines(lines)
    print(f'{len(npy)} npy copied, {len(lines)} score lines:'); print(''.join(l.split('\t')[0] + '\t' + l.split('\t')[1] + '\n' for l in lines))


if __name__ == '__main__':
    {'make': lambda: make(sys.argv[2], sys.argv[3], ' '.join(sys.argv[4:])), 'fetch': lambda: fetch(sys.argv[2])}[sys.argv[1]]()
