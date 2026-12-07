"""Run two isolated tenfold ablations, using the same two GPUs sequentially."""
from pathlib import Path
import csv, hashlib, json, os, statistics, subprocess, sys, time, traceback

CODE = Path(__file__).resolve().parent
PLAN = json.loads((CODE / 'plan.json').read_text())
ROOT = Path(PLAN['result_root'])
LOGS = Path(PLAN['log_root'])
PYTHON = sys.executable
ENV = os.environ.copy()
ENV.update(CUDA_VISIBLE_DEVICES=','.join(map(str, PLAN['gpus'])), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)


def status(**data):
    data.update(pid=os.getpid(), updated_unix=time.time(), gpus=PLAN['gpus'])
    write(ROOT / 'supervisor_status.json', data)
    print('STATUS', json.dumps(data), flush=True)


def integrity(arm):
    folder = CODE / arm
    spec = read(folder / 'manifest.json')
    assert read(folder / 'cpu_preflight.json')['status'] == 'passed'
    assert hashlib.sha256(Path(spec['config']).read_bytes()).hexdigest() == spec['config_sha256']
    assert hashlib.sha256(Path(spec['subject_csv']).read_bytes()).hexdigest() == PLAN['subject_csv_sha256']
    for name, expected in spec['code_sha256'].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected, name
    return spec


def wait_gpus(arm):
    started = time.time()
    while True:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        free = {int(s.split(',')[0]): int(s.split(',')[1]) for s in output.splitlines()}
        if free[PLAN['gpus'][0]] >= 12000 and free[PLAN['gpus'][1]] >= 7500:
            return
        status(status='waiting_for_two_gpus', arm=arm, free_mib=free)
        if time.time() - started > 12 * 3600:
            raise RuntimeError('12hour GPU wait limit')
        time.sleep(30)


def summarize(arm, spec):
    result = Path(spec['result_root'])
    evaluation = read(result / 'evaluation.json')
    assert evaluation['completed_folds'] == 10
    cohort = {r['SUB_ID']: int(r['DX_GROUP']) for r in csv.DictReader(Path(spec['subject_csv']).open())}
    predictions = []
    for fold in PLAN['folds']:
        folder = result / f'fold_{fold}'
        completed = read(folder / 'completion.json')
        assert completed['updates'] == 1600 and completed['validation_evaluations'] == 40
        with (folder / 'best_predictions.csv').open() as stream:
            for row in csv.DictReader(stream):
                assert cohort[row['SUB_ID']] == int(row['label'])
                row['fold'] = fold
                predictions.append(row)
    assert len(predictions) == len({r['SUB_ID'] for r in predictions}) == 223
    with (result.parent / 'oof_predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
    y = [int(r['label']) for r in predictions]
    pred = [int(r['prediction']) for r in predictions]
    baseline = read(Path(PLAN['baseline_result']) / 'evaluation.json')
    paired = []
    for current, previous in zip(evaluation['folds'], baseline['folds']):
        assert current['fold'] == previous['fold']
        paired.append({'fold': current['fold'], **{k: current[k] - previous[k] for k in evaluation['fold_mean']}})
    summary = {'arm': arm, 'completed_folds': 10, 'fold_mean': evaluation['fold_mean'],
               'fold_std': {k: statistics.stdev(f[k] for f in evaluation['folds']) for k in evaluation['fold_mean']},
               'baseline_fold_mean': baseline['fold_mean'],
               'paired_mean_difference': {k: evaluation['fold_mean'][k] - baseline['fold_mean'][k] for k in evaluation['fold_mean']},
               'paired_fold_differences': paired,
               'pooled_subject_metrics': {'n': 223, 'accuracy': float(accuracy_score(y, pred)),
                                          'f1_als': float(f1_score(y, pred)), 'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
                                          'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist()},
               'parameters': spec['expected_parameters'], 'limitation': PLAN['selection']}
    write(result.parent / 'summary.json', summary)
    return summary


def run_arm(arm):
    spec = integrity(arm)
    if arm == 'C_stream75':
        preparation = read(Path(PLAN['data_root_c']) / 'preparation_complete.json')
        assert preparation['status'] == 'passed' and preparation['subjects'] == 223
    wait_gpus(arm)
    for stage, extra in [('smoke', ['--smoke']), ('train', [])]:
        path = Path(spec['log_root']) / (stage + '.log')
        with path.open('x') as stream:
            p = subprocess.Popen([PYTHON, '-u', str(CODE / arm / 'train.py'), '--manifest', str(CODE / arm / 'manifest.json')] + extra,
                                 cwd=CODE / arm, env=ENV, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            status(status='preflight' if stage == 'smoke' else 'training', arm=arm, child_pid=p.pid,
                   log=str(path), c_preparation_pid=PREP.pid)
            rc = p.wait()
        if rc:
            raise RuntimeError(f'{arm} {stage} failed with code {rc}; see {path}')
        if stage == 'smoke':
            proof = read(Path(spec['preflight_root']) / 'smoke_pass.json')
            assert proof['status'] == 'passed' and proof['updates'] == 4
            assert proof['samples_seen'] == 71 and proof['partial_batch'] == 11 and proof['validation']['n'] == 23
    return summarize(arm, spec)


if __name__ == '__main__':
    integrity('B_ffn2')
    integrity('C_stream75')
    assert not (ROOT / 'launch_guard.json').exists(), 'This supervisor must launch only once'
    write(ROOT / 'launch_guard.json', {'pid': os.getpid(), 'started_unix': time.time()})
    prep_log = (LOGS / 'C_prepare_all.log').open('x')
    prep_env = os.environ.copy()
    prep_env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    PREP = subprocess.Popen([PYTHON, '-u', str(CODE / 'prepare75.py'), '--plan', str(CODE / 'plan.json'), '--workers', '2'],
                            cwd=CODE, env=prep_env, stdin=subprocess.DEVNULL, stdout=prep_log, stderr=subprocess.STDOUT)
    summaries = {}
    failures = {}
    for arm in ['B_ffn2', 'C_stream75']:
        try:
            if arm == 'C_stream75':
                status(status='waiting_for_c_preparation', arm=arm, child_pid=PREP.pid)
                if PREP.wait():
                    raise RuntimeError(f'C input preparation failed; see {prep_log.name}')
            summaries[arm] = run_arm(arm)
        except Exception as error:
            traceback.print_exc()
            failures[arm] = repr(error)
            write(ROOT / (arm + '_failure.json'), {'status': 'failed', 'error': repr(error), 'time_unix': time.time()})
    prep_log.close()
    write(ROOT / 'comparison.json', {'baseline': read(Path(PLAN['baseline_result']) / 'evaluation.json')['fold_mean'],
                                     'arms': summaries, 'failures': failures, 'plan': PLAN})
    status(status='completed' if not failures else 'completed_with_failures', completed_arms=list(summaries), failures=failures,
           comparison=str(ROOT / 'comparison.json'))
