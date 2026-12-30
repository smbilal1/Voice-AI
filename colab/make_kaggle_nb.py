"""Write colab/VocalMorph_Kaggle.ipynb: the Colab notebook's steps for a Kaggle notebook.

Differences from Colab: the code comes from an attached Kaggle dataset (read-only, under
/kaggle/input), keys from Kaggle Secrets (Add-ons > Secrets), jobs live in /kaggle/working
(kept only in a saved version: download what you need), one of the two T4s is used, and the
studio opens through a Cloudflare link only.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

INTRO = """# VocalMorph dubbing studio on Kaggle

**Before the first run**
1. **Phone-verify** your Kaggle account (profile > Settings), so GPU and internet can be turned on.
2. Upload **`VocalMorph_colab.zip`** as a dataset: *Add Input > Upload > New Dataset*, name it `vocalmorph`.
   (After a code update: open that dataset and add a *New Version* with the new zip.)
3. *Add-ons > Secrets*: add `OPENAI_API_KEY` (ChatGPT listens to the Urdu, fixes what Whisper
   misheard and writes the dub lines), and optionally `GEMINI_API_KEY` (used when ChatGPT fails, or
   instead of it) and `HF_TOKEN`. At least one AI key is needed. Tick each one for this notebook.
   To keep your jobs between sessions, also add `HF_SAVE_TOKEN`: a Hugging Face token with **Write**
   access (huggingface.co > Settings > Access Tokens > Create new token > Write).
4. Right panel *Session options*: **Accelerator: GPU T4 x2** (not P100), **Internet: on**.

**Every time:** *Run All*, then click the link that cell 3 prints. Keep this tab open while it works.

Kaggle deletes `/kaggle/working` when a session ends, so your jobs are kept in a **private Hugging Face
dataset** (`<your name>/vocalmorph-jobs`): cell 1b brings them back at the start, saves new work every
10 minutes, and the cell *Save my jobs now* saves at once (run it before you stop).
For a long batch without the tab open, use cell 4 with *Save Version > Save & Run All*."""

SETUP = r'''# 1. Setup (about 3-5 minutes)
import os, re, sys, json, time, shutil, zipfile, subprocess
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '0'      # Kaggle's "T4 x2": the studio uses one card
Path('/kaggle/temp').mkdir(parents=True, exist_ok=True)
WORK = Path('/kaggle/working')
APP = Path('/kaggle/temp/VocalMorph')
INPUT = Path('/kaggle/input')

gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip()
assert gpu, 'No GPU. Session options (right panel) > Accelerator > GPU T4 x2, then run again.'
print('GPU:', gpu)
if 'P100' in gpu:
    print('Note: the P100 may not work with this PyTorch. Choose GPU T4 x2 if anything fails.')

# The code: the zip in the attached dataset (Kaggle may have unpacked it already).
zips = sorted(INPUT.rglob('VocalMorph_colab.zip'))
servers = sorted(INPUT.rglob('colab/colab_server.py'))
shutil.rmtree(APP, ignore_errors=True)
if zips:
    zipfile.ZipFile(zips[-1]).extractall(APP)
elif servers:
    shutil.copytree(servers[-1].parent.parent, APP)
else:
    raise SystemExit('Add your VocalMorph_colab.zip as a dataset first (Add Input > Upload).')
print('Code from:', (zips or servers)[-1])
(WORK / 'work').mkdir(parents=True, exist_ok=True)

if not shutil.which('ffmpeg'):
    print('Installing ffmpeg...')
    subprocess.run('apt-get -qq update && apt-get -qq install -y ffmpeg > /dev/null', shell=True)
assert shutil.which('ffmpeg'), 'ffmpeg is missing and could not be installed: turn Internet on and run again.'

# Keep Kaggle's own torch: installing another one breaks its CUDA setup.
import torch, torchaudio
keep = Path('/kaggle/temp/keep_torch.txt')
# Keep this machine's own NumPy too: its Numba (used by librosa) refuses a newer one
# (Kaggle: NumPy 2.2 or less, Colab: 2.4 or less), and our installs would upgrade it.
import numpy
keep.write_text(f"torch=={torch.__version__.split('+')[0]}\ntorchaudio=={torchaudio.__version__.split('+')[0]}\n"
                f"numpy=={numpy.__version__}\n")
torch_before = torch.__version__

def pip(*pkgs):
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-c', str(keep), *pkgs],
                       capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr)[-3000:]

print('Installing (2-4 min)...')
ok, out = pip('omnivoice==0.2.1', 'faster-whisper==1.2.1', 'ctranslate2==4.8.3', 'demucs==4.1.0',
              'transformers==5.17.0', 'accelerate==1.15.0', 'fastapi', 'uvicorn', 'python-multipart',
              'soundfile', 'librosa', 'requests', 'yt-dlp[default]')
if not ok:
    print(out)
    raise SystemExit('Install failed: copy the text above and send it to Claude.')
if tuple(int(x) for x in torchaudio.__version__.split('+')[0].split('.')[:2]) >= (2, 9):
    if subprocess.run([sys.executable, '-c', 'import torchcodec'], capture_output=True).returncode != 0:
        ok, out = pip('torchcodec')
        if not ok:
            print(out)
            raise SystemExit('Installing torchcodec failed: send the text above to Claude.')
# Speaker detection keeps each person's voice the same on every line. pyannote needs NumPy 2.2.2+
# (Kaggle ships 2.1): allow NumPy 2.2.x, which Kaggle's Numba also accepts (tested 2026-11-22).
if tuple(int(x) for x in numpy.__version__.split('.')[:3]) < (2, 2, 2):
    keep.write_text(''.join(l + '\n' for l in keep.read_text().splitlines() if not l.startswith('numpy'))
                    + 'numpy>=2.2.2,<2.3\n')
ok, out = pip('pyannote.audio==4.0.7')
if ok:
    print('Speaker detection (pyannote): installed')
else:
    print(out[-1500:])
    print('Speaker detection (pyannote): could NOT install (text above). Dubs still work, but each line copies')
    print('its voice from its own short clip, so one person can sound different from line to line.')

# Numba must accept this NumPy (librosa needs Numba): if not, step NumPy down to what it accepts.
r = subprocess.run([sys.executable, '-c', 'import numba, librosa.core.audio'], capture_output=True, text=True)
m = re.search(r'Numba needs NumPy ([0-9.]+) or less', r.stderr)
if m:
    print(f'Numba needs NumPy {m.group(1)} or less: installing that...')
    keep.write_text(''.join(l + '\n' for l in keep.read_text().splitlines() if not l.startswith('numpy')))
    ok, out = pip(f'numpy<={m.group(1)}.99')
    r = subprocess.run([sys.executable, '-c', 'import numba, librosa.core.audio'], capture_output=True, text=True)
if r.returncode != 0:
    print(r.stderr[-2000:])
    raise SystemExit('Audio tools (librosa/Numba) do not load: send the text above to Claude.')
check = subprocess.run([sys.executable, '-c', 'import torch; print(torch.__version__, torch.cuda.is_available())'],
                       capture_output=True, text=True).stdout.strip()
print('torch:', check)
assert check.startswith(torch_before) and check.endswith('True'), 'torch changed or lost the GPU: send this to Claude.'
print('YouTube links:', 'ready' if shutil.which('node') else 'may fail (no Node.js); uploading files always works')
print('Setup done.')'''

URDU = r'''# 2. Urdu Whisper model (about 10 minutes the first time in a session)
# To skip this next time: upload the folder whisper-large-v3-urdu-ct2 as a dataset and attach it,
# or save this notebook's output (it is written to /kaggle/working/models) as a dataset.
UR_LOCAL = WORK / 'models' / 'whisper-large-v3-urdu-ct2'
found = [p.parent for p in INPUT.rglob('whisper-large-v3-urdu-ct2/model.bin')]
if found:
    UR_LOCAL = found[0]
    print('Urdu model from the attached dataset:', UR_LOCAL)
elif not (UR_LOCAL / 'model.bin').exists():
    print('Converting kingabzpro/whisper-large-v3-urdu (same settings as at home)...')
    tmp = Path('/kaggle/temp/urdu-ct2')
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run(['ct2-transformers-converter', '--model', 'kingabzpro/whisper-large-v3-urdu',
                    '--output_dir', str(tmp), '--copy_files', 'tokenizer_config.json', 'preprocessor_config.json',
                    'vocab.json', 'merges.txt', 'added_tokens.json', 'special_tokens_map.json', 'normalizer.json',
                    '--quantization', 'int8', '--low_cpu_mem_usage'], check=True)
    from huggingface_hub import hf_hub_download
    shutil.copy(hf_hub_download('Systran/faster-whisper-large-v3', 'tokenizer.json'), tmp / 'tokenizer.json')
    shutil.copytree(tmp, UR_LOCAL, dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
print('Urdu model ready:', UR_LOCAL)'''

START = r'''# 3. Start the studio (prints your link)
OMNIVOICE_STEPS = 16   # 16 = same as at home. 32 = best quality, about 2x slower per line.

from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
env = dict(os.environ)
def secret(name):
    try:
        return secrets.get_secret(name)
    except Exception:
        return None
for name in ('OPENAI_API_KEY', 'GEMINI_API_KEY'):
    env[name] = secret(name) or ''
if not (env['OPENAI_API_KEY'] or env['GEMINI_API_KEY']):
    raise SystemExit('Add OPENAI_API_KEY (or GEMINI_API_KEY) in Add-ons > Secrets and tick it for this notebook.')
if not env['OPENAI_API_KEY']:
    print('No OPENAI_API_KEY secret: Gemini listens and writes the dub lines instead of ChatGPT.')
for name, note in (('HF_TOKEN', 'speaker detection is skipped'),):
    # Speaker detection can use the jobs-saving token too (same Hugging Face account).
    value = secret(name) or (secret('HF_SAVE_TOKEN') if name == 'HF_TOKEN' else None)
    if value:
        env[name] = value
    else:
        print(f'No {name} secret: {note}.')

# Whisper (ctranslate2 4.x) is built for CUDA 12: it needs libcublas.so.12 and cuDNN 9.
# Usually torch brought them. Newer machines ship torch with CUDA 13 instead: then CUDA 12's
# libraries go into a folder of their own (installed next to torch, they could replace
# torch's cuDNN and break OmniVoice and Demucs on the GPU).
import glob, site
def cuda_lib_dirs(roots, names=('libcublas.so.12', 'libcudnn.so.9')):
    return sorted({str(Path(p).parent) for root in roots for name in names
                   for p in glob.glob(f'{root}/nvidia/**/{name}', recursive=True)})
libs = cuda_lib_dirs(site.getsitepackages())
if not cuda_lib_dirs(site.getsitepackages(), ('libcublas.so.12',)):
    CU12 = Path('/kaggle/temp/cu12libs')
    if not cuda_lib_dirs([CU12], ('libcublas.so.12',)):
        print('No CUDA 12 cuBLAS on this machine (Whisper needs it): installing it (about 1 min)...')
        r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--target', str(CU12),
                            'nvidia-cublas-cu12', 'nvidia-cudnn-cu12==9.*'], capture_output=True, text=True)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-3000:])
            raise SystemExit('Installing the CUDA 12 libraries failed: send the text above to Claude.')
    libs = cuda_lib_dirs([CU12])
env['LD_LIBRARY_PATH'] = ':'.join(libs + [env.get('LD_LIBRARY_PATH', '')])
env.update({
    'CUDA_VISIBLE_DEVICES': '0',
    'DUB_WORK_DIR': str(WORK / 'work'),
    'VOICE_STUDIO_DIR': str(WORK / 'voice_studio'),
    'WHISPER_DEVICE': 'cuda', 'WHISPER_COMPUTE': 'float16',
    'DIARIZE_DEVICE': 'cuda',
    'WHISPER_MODEL_UR': str(UR_LOCAL),
    'HF_HOME': '/kaggle/temp/hf_cache', 'TORCH_HOME': '/kaggle/temp/torch_cache',
    'OMNIVOICE_STEPS': str(OMNIVOICE_STEPS),
    'PYTHONUNBUFFERED': '1',
})

for pattern in ('colab.colab_server', 'cloudflared tunnel', 'dubbing/dub.py'):   # an earlier run of this cell
    subprocess.run(['pkill', '-f', pattern])
time.sleep(1)
smoke = """
import numpy as np, torch, torchaudio
print('torch', torch.__version__, 'CUDA', torch.version.cuda)
from faster_whisper import WhisperModel
m = WhisperModel('tiny', device='cuda', compute_type='float16')
list(m.transcribe(np.zeros(16000, dtype=np.float32))[0])
torchaudio.save('/kaggle/temp/_check.wav', torch.zeros(1, 16000), 16000)
torchaudio.load('/kaggle/temp/_check.wav')
import omnivoice, demucs.separate
print('ok')
"""
r = subprocess.run([sys.executable, '-c', smoke], env=env, capture_output=True, text=True, cwd='/kaggle/temp')
if r.stdout.strip().splitlines()[-1:] != ['ok']:
    print((r.stdout + r.stderr)[-3000:])
    print('CUDA libraries given to Whisper:', libs)
    raise SystemExit('A part of the studio does not work on this Kaggle session: send the text above to Claude.')
filters = subprocess.run(['ffmpeg', '-hide_banner', '-filters'], capture_output=True, text=True).stdout
if ' ass ' not in filters:
    print('Note: this ffmpeg cannot draw styled subtitles; Clipping works, but rendering clips will fail.')
print('Checks passed.')

server_log = open('/kaggle/temp/server.log', 'w')
subprocess.Popen([sys.executable, '-X', 'utf8', '-m', 'uvicorn', 'colab.colab_server:app',
                  '--host', '127.0.0.1', '--port', '9001'], cwd=APP, env=env,
                 stdout=server_log, stderr=subprocess.STDOUT)
import requests
for _ in range(120):
    try:
        if requests.get('http://127.0.0.1:9001/', timeout=2).ok:
            break
    except requests.RequestException:
        pass
    time.sleep(1)
else:
    print(open('/kaggle/temp/server.log').read()[-3000:])
    raise SystemExit('The studio did not start: send the text above to Claude.')

cf = Path('/kaggle/temp/cloudflared')
if not cf.exists():
    subprocess.run(['wget', '-q', '-O', str(cf),
                    'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'], check=True)
    os.chmod(cf, 0o755)
tunnel_log = open('/kaggle/temp/tunnel.log', 'w')
subprocess.Popen([str(cf), 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:9001'],
                 stdout=tunnel_log, stderr=subprocess.STDOUT)
link = None
for _ in range(60):
    m = re.search(r'https://[-a-z0-9]+\.trycloudflare\.com', open('/kaggle/temp/tunnel.log').read())
    if m:
        link = m.group(0)
        break
    time.sleep(1)
from IPython.display import HTML, display
if link:
    display(HTML(f'<h3>Studio: <a href="{link}" target="_blank">{link}</a></h3>'))
    print('Keep this tab open. Download finished videos before stopping the session.')
else:
    print(open('/kaggle/temp/tunnel.log').read()[-2000:])
    print('No link: check that Internet is on (Session options), then run this cell again.')'''

BATCH = r'''# 4. Optional: dub a whole folder of parts without the page (Urdu -> English)
# Attach the parts folder (made by split_long_video.bat) as a dataset, write its name below,
# then Save Version > Save & Run All: it runs in the background, the tab can be closed.
PARTS_FOLDER = ''          # e.g. 'LADAKHA-DREAM-ON-SnapYT App parts'; empty = skip this cell
DIRECTION = 'ur-en'
AI = 'openai'              # ChatGPT, then Gemini, then Google Translate; or 'gemini'
if PARTS_FOLDER:
    import requests
    API = 'http://127.0.0.1:9001'
    src = next((p.parent for p in INPUT.rglob('parts.json') if p.parent.name == PARTS_FOLDER), None)
    assert src, f'No attached folder named {PARTS_FOLDER!r} with a parts.json in it'
    folder = WORK / PARTS_FOLDER               # a writable copy (the join writes next to the parts)
    shutil.copytree(src, folder, dirs_exist_ok=True)

    def wait(job, until):
        last = None
        while True:
            st = requests.get(f'{API}/dub/jobs/{job}', timeout=30).json()
            now = (st.get('state'), st.get('stage'))
            if now != last:
                print(f'   {time.strftime("%H:%M:%S")} {now[0]} {now[1] or ""}', flush=True)
                last = now
            if st.get('state') in until or st.get('state') == 'error':
                return st
            time.sleep(10)

    done = {json.loads(s.read_text()).get('filename') for s in (WORK / 'work').glob('job_*/status.json')
            if json.loads(s.read_text()).get('state') == 'done'}
    for video in sorted(folder.glob('*.mp4')):
        if video.name in done or video.stem.endswith(('_en', '_ur')):
            continue
        print(f'\n{video.name}', flush=True)
        with open(video, 'rb') as f:
            r = requests.post(f'{API}/dub/jobs', files={'video': (video.name, f, 'video/mp4')},
                              data={'direction': DIRECTION, 'ai': AI}, timeout=600)
        if not r.ok:
            print('   upload failed:', r.text[:300]); continue
        job = r.json()['id']
        st = wait(job, ('ready', 'done'))
        if st.get('state') == 'error':
            print('   error:', st.get('error')); continue
        r = requests.post(f'{API}/dub/jobs/{job}/generate', json={'ai': AI}, timeout=60)
        if not r.ok:
            print('   generate failed:', r.text[:300]); continue
        st = wait(job, ('done',))
        print('   ', 'done' if st.get('state') == 'done' else f"error: {st.get('error')}")
    subprocess.run([sys.executable, '-X', 'utf8', str(APP / 'dubbing' / 'chunks.py'), 'join', str(folder), '--partial'],
                   env={**os.environ, 'DUB_WORK_DIR': str(WORK / 'work')})
    print(f'\nAll parts processed. The joined video is in /kaggle/working/{PARTS_FOLDER} (Output panel).')'''

JOBS = r"""# 1b. Your past jobs (Kaggle deletes /kaggle/working when a session ends)
# They are kept in a private Hugging Face dataset of yours: brought back here, saved every 10 minutes.
import threading
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from kaggle_secrets import UserSecretsClient

def _secret(name):
    try:
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None

HF_SAVE = _secret('HF_SAVE_TOKEN') or _secret('HF_TOKEN')
JOBS_REPO = None
KEEP = ['work/**', 'voice_studio/**']
SKIP = ['**/separated/**', '**/sep/**', '**/xdub_*/audio.wav', '**/*.tmp', '**/progress.txt', '**/__pycache__/**']

def _can_write(me):
    # A token's role: "write", or "fineGrained" (then it needs write access to your repos).
    token = (me.get('auth') or {}).get('accessToken') or {}
    return token.get('role') in ('write', 'fineGrained', None)

def _restore(api):
    # Fast download first. Hugging Face's newer download system (Xet) sometimes reports
    # "File size mismatch" on a file: then each file is fetched on its own, with a plain download,
    # and only files that still fail are skipped.
    try:
        snapshot_download(JOBS_REPO, repo_type='dataset', local_dir=str(WORK), token=HF_SAVE, allow_patterns=KEEP)
        return []
    except Exception as e:
        print('The quick download stopped (' + str(e)[:120] + '); fetching file by file instead...')
    shutil.rmtree(WORK / '.cache' / 'huggingface', ignore_errors=True)      # half-finished downloads
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    try:
        import huggingface_hub.constants as hc
        hc.HF_HUB_DISABLE_XET = True
    except Exception:
        pass
    bad = []
    for f in api.list_repo_files(JOBS_REPO, repo_type='dataset'):
        if not f.startswith(('work/', 'voice_studio/')) or (WORK / f).exists():
            continue
        try:
            hf_hub_download(JOBS_REPO, f, repo_type='dataset', local_dir=str(WORK), token=HF_SAVE)
        except Exception:
            bad.append(f)
    return bad

if HF_SAVE:
    api = HfApi(token=HF_SAVE)
    try:
        me = api.whoami()
    except Exception as e:
        me = None
        print('Your Hugging Face token was not accepted:', str(e)[:200])
        print('Check the secret HF_SAVE_TOKEN (huggingface.co > Settings > Access Tokens), then run this cell again.')
    if me and not _can_write(me):
        print('Your HF_SAVE_TOKEN can only read. Make a token with WRITE access (huggingface.co > Settings >')
        print('Access Tokens), put it in the secret HF_SAVE_TOKEN, then run this cell again.')
    elif me:
        JOBS_REPO = f"{me['name']}/vocalmorph-jobs"
        try:
            api.create_repo(JOBS_REPO, repo_type='dataset', private=True, exist_ok=True)
        except Exception as e:
            JOBS_REPO = None
            print('Your token cannot make your private jobs dataset:', str(e)[:200])
            print('Make a token with WRITE access (huggingface.co > Settings > Access Tokens), put it in the')
            print('secret HF_SAVE_TOKEN, then run this cell again.')
    if JOBS_REPO:
        try:
            print('Bringing back your past jobs from', JOBS_REPO, '(private) ...')
            bad = _restore(api)
            found = len(list((WORK / 'work').glob('job_*'))) + len(list((WORK / 'work' / 'clips').glob('clip_*')))
            print(f'{found} past job(s) back: they show in "Previous jobs" / "Previous videos".')
            if bad:
                print(f'{len(bad)} file(s) could not be brought back this time (a download problem at Hugging Face,')
                print('not your token); they stay saved there. First ones:', ', '.join(bad[:5]))
        except Exception as e:
            print('Could not bring back your past jobs:', str(e)[:300])
            print('This is a download problem, not your token: new work is still saved to', JOBS_REPO)
else:
    print('No HF_SAVE_TOKEN secret: jobs are lost when this session ends (see the notes at the top).')

def save_jobs(note='autosave'):
    # Only new or changed files are sent; finished jobs are not uploaded again.
    if not JOBS_REPO:
        return False
    try:
        HfApi(token=HF_SAVE).upload_folder(folder_path=str(WORK), repo_id=JOBS_REPO, repo_type='dataset',
                                           allow_patterns=KEEP, ignore_patterns=SKIP, commit_message=note)
        return True
    except Exception as e:
        print('Saving your jobs failed:', str(e)[:200])
        return False

def _autosave():
    while True:
        time.sleep(600)
        save_jobs()

if JOBS_REPO and not globals().get('_autosave_on'):
    threading.Thread(target=_autosave, daemon=True).start()
    _autosave_on = True
    print('New work is saved every 10 minutes. Before stopping: run the cell "Save my jobs now".')"""

SAVE_NOW = r"""# Save my jobs now (run this before you stop the session)
print('Saved to', JOBS_REPO) if save_jobs('saved by hand') else print('Not saved: see the message above / in cell 1b.')"""

LOGS = r'''# 5. If something goes wrong: show the logs
print(open('/kaggle/temp/server.log').read()[-4000:])
logs = sorted((WORK / 'work').rglob('job.log'), key=lambda p: p.stat().st_mtime)
if logs:
    print(f'\n===== {logs[-1].parent.name} =====')
    print(logs[-1].read_text(encoding='utf-8', errors='replace')[-4000:])'''


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {"cells": [cell("markdown", INTRO), cell("code", SETUP), cell("code", JOBS), cell("code", URDU),
                cell("code", START), cell("markdown", "### Optional cells"), cell("code", SAVE_NOW),
                cell("code", BATCH), cell("code", LOGS)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 4}
out = HERE / "VocalMorph_Kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
