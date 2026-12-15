"""Kaggle kernels for the additional seeds, the CPU/GPU training comparison and the shared-detector analyses. Built from the tested sources in code/.

  skyfuse-rev-ir        GPU  thermal + shared variants, seeds 1-2 (then seed-0 retrain); gradient conflict + AdaBN
  skyfuse-rev-rgb       GPU  RGB variants, seeds 1-2 (then seed-0 retrain)
  skyfuse-rev-gpumatch  GPU  thermal YOLO11n on GPU with the CPU run's schedule, seeds 0-2, test AP per epoch
  skyfuse-rev-cpu-s{0,1,2} CPU  thermal YOLO11n trained on CPU only (10-h budget), one checkpoint per epoch
"""
import sys
from build_kernels import kernel, writefile, USER

ULTRA = "ultralytics==8.4.184"  # version of the original runs

SETUP = f"""
import subprocess, sys, os, json, time, glob, shutil
os.makedirs('/tmp/code', exist_ok=True); os.chdir('/tmp/code')
OUT = '/kaggle/working'
for attempt in range(4):  # retry: transient network failures on the worker
    if subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '{ULTRA}']).returncode == 0:
        break
    time.sleep(30)
import torch
print('torch', torch.__version__, 'GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'cpus', os.cpu_count())
DEVICES = ','.join(str(i) for i in range(torch.cuda.device_count())) or 'cpu'
from ultralytics import YOLO
for w in ('yolo11n.pt', 'yolo11s.pt', 'yolov5su.pt'):  # download once, before parallel training processes start
    for attempt in range(5):
        try:
            YOLO(w); break
        except Exception as e:
            print('weights download failed, retrying', e); time.sleep(30)
"""

UNPACK = """
parts = sorted(glob.glob('/kaggle/input/**/antiuav_prep.tar.part_*', recursive=True))
print('prep parts', parts)
r = subprocess.run('cat ' + ' '.join(parts) + ' | tar -C /tmp -xf -', shell=True); assert r.returncode == 0
print(os.listdir('/tmp/skyfuse_au/prep'))
"""

CODE = [writefile(f) for f in ("fusion_core.py", "antiuav_pipeline.py", "analyze_antiuav.py", "train_queue.py",
                               "rgb_small_trial.py", "yolo11-p2.yaml", "rev_seeds.py")]


def run(cmd, log):
    return f"""
with open(OUT + '/{log}', 'a') as lf:
    r = subprocess.run({cmd}, stdout=lf, stderr=subprocess.STDOUT)
print('exit', r.returncode); print(open(OUT + '/{log}').read()[-5000:])
"""


def rev_cells(title, setname, deadline_h, post=""):
    return [f"#MD# SkyFuse revision - {title}", SETUP, *CODE, writefile("shared_analysis.py"), writefile("epoch_eval.py"), UNPACK,
            run(f"[sys.executable, 'rev_seeds.py', '--work', '/tmp/skyfuse_au', '--out', OUT, '--devices', DEVICES, "
                f"'--set', '{setname}', '--deadline_h', '{deadline_h}']", setname.lower() + ".log"),
            post,
            """
for d in glob.glob(OUT + '/runs/*/weights'):  # best/last are kept in OUT/weights; epoch checkpoints are analysed above
    shutil.rmtree(d, ignore_errors=True)
shutil.rmtree(OUT + '/runs/claims', ignore_errors=True)
print(sorted(os.listdir(OUT)))
"""]


IR_POST = """
runs = OUT + '/runs'
shared = sorted(n for n in os.listdir(runs) if n.startswith(('joint_', 'jointpad_')) and glob.glob(f'{runs}/{n}/weights/epoch*.pt'))
for n in shared:  # gradient conflict over training, per shared detector
    tset = 'IRpad' if n.startswith('jointpad') else 'IR'
""" + run("[sys.executable, 'shared_analysis.py', 'grad', '--work', '/tmp/skyfuse_au', '--run', f'{n}={runs}/{n}', "
          "'--thermal_set', tset, '--imgsz', '960', '--k', '8', '--bs', '16', '--out', OUT + '/grad_conflict.json']",
          "shared_analysis.log").replace("\n", "\n    ") + """
models = []
for n in sorted(os.listdir(OUT + '/weights')):  # AdaBN on shared detectors, a separate thermal model as control
    if n.endswith('.pt') and n.startswith(('joint_', 'jointpad_', 'ir_nP2_640_s1_')):
        models += ['--model', n[:-3] + '=' + OUT + '/weights/' + n]
""" + run("[sys.executable, 'shared_analysis.py', 'adabn', '--work', '/tmp/skyfuse_au', *models, '--cams', 'IR,RGB', "
          "'--n', '1024', '--out', OUT + '/adabn.json']", "shared_analysis.log")

GPUMATCH_POST = """
runs = OUT + '/runs'
specs = []
for n in sorted(os.listdir(runs)):
    if n.startswith('ir_n640_lin23'):
        specs += ['--run', f'{n}={runs}/{n}']
""" + run("[sys.executable, 'epoch_eval.py', '--work', '/tmp/skyfuse_au', *specs, '--out', OUT + '/epoch_eval_gpu.json']",
          "epoch_eval.log") + """
for n in os.listdir(runs):
    csv = f'{runs}/{n}/results.csv'
    if os.path.exists(csv):
        shutil.copy(csv, f'{OUT}/{n}_results.csv')
"""


def cpu_cells(seed):
    return [f"#MD# SkyFuse revision - YOLO11n thermal detector trained on CPU only, seed {seed}\n"
            "Same command as the CPU trial of the paper (10-hour budget, default linear schedule), plus a checkpoint per "
            "epoch for convergence curves.",
            SETUP, *[writefile(f) for f in ("fusion_core.py", "antiuav_pipeline.py", "analyze_antiuav.py", "cpu_trial.py")],
            UNPACK,
            run(f"[sys.executable, 'cpu_trial.py', '--work', '/tmp/skyfuse_au', '--out', OUT, '--model', 'yolo11n.pt', "
                f"'--epochs', '30', '--hours', '10', '--imgsz', '640', '--workers', '4', '--seed', '{seed}', '--save_period', '1']",
                "cpu_trial.log")]


def cpueval_cells(seed):
    find = f"""
cands = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/cpu_trial.json', recursive=True)]
rd = [c for c in cands if json.load(open(c + '/cpu_trial.json'))['seed'] == {seed}]
print(cands, rd); rd = rd[0] + '/train'
torch.set_num_threads(os.cpu_count())
"""
    return [f"#MD# SkyFuse revision - test AP50 of every per-epoch checkpoint of the CPU-only thermal YOLO11n, seed {seed} "
            "(CPU session; no GPU is needed for scoring).",
            SETUP, *[writefile(f) for f in ("fusion_core.py", "antiuav_pipeline.py", "analyze_antiuav.py", "epoch_eval.py")],
            UNPACK, find,
            run(f"[sys.executable, 'epoch_eval.py', '--work', '/tmp/skyfuse_au', '--device', 'cpu', '--run', 'cpu_s{seed}=' + rd, "
                f"'--out', OUT + '/epoch_eval_cpu_s{seed}.json']", "epoch_eval.log")]


if __name__ == "__main__" and sys.argv[1:] == ["cpueval"]:
    for sd in (0, 1, 2):
        kernel(f"skyfuse-rev-cpueval-s{sd}", cpueval_cells(sd), gpu=False,
               kernels=[f"{USER}/skyfuse-antiuav-prep", f"{USER}/skyfuse-rev-cpu-s{sd}"])
elif __name__ == "__main__":
    src = [f"{USER}/skyfuse-antiuav-prep"]
    kernel("skyfuse-rev-ir", rev_cells("Thermal and shared variants (seeds 1, 2, then 0) and shared-detector analyses",
                                       "REV_IR", 9.0, IR_POST), gpu=True, kernels=src)
    kernel("skyfuse-rev-rgb", rev_cells("RGB variants (seeds 1, 2, then 0)", "REV_RGB", 9.5), gpu=True, kernels=src)
    kernel("skyfuse-rev-gpumatch", rev_cells("GPU training with the CPU run's schedule (seeds 0-2), test AP per epoch",
                                             "GPUMATCH", 3.0, GPUMATCH_POST), gpu=True, kernels=src)
    for sd in (0, 1, 2):
        kernel(f"skyfuse-rev-cpu-s{sd}", cpu_cells(sd), gpu=False, kernels=src)
