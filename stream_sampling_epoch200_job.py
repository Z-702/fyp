"""Independent nohup worker: prepare one input ratio, train ten folds, summarize."""
from pathlib import Path
import argparse, csv, hashlib, json, os, statistics, subprocess, sys, time, traceback


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def summarize(spec, plan):
    root = Path(spec['result_root'])
    evaluation = read(root / 'evaluation.json')
    assert evaluation['completed_folds'] == 10
    cohort = {r['SUB_ID']: int(r['DX_GROUP']) for r in csv.DictReader(Path(spec['subject_csv']).open())}
    rows = []
    for fold in range(10):
        completion = read(root / f'fold_{fold}' / 'completion.json')
        assert completion['epochs'] == 200 and completion['validation_evaluations'] == 40
        expected = (completion['training_samples_per_epoch'] + 19) // 20 * 200
        assert completion['updates'] == expected
        assert completion['samples_seen'] == completion['training_samples_per_epoch'] * 200
        epochs = [json.loads(line) for line in (root / f'fold_{fold}' / 'train_epochs.jsonl').read_text().splitlines()]
        assert [e['epoch'] for e in epochs] == list(range(1, 201))
        assert all(e['samples_seen'] == completion['training_samples_per_epoch'] for e in epochs)
        for row in csv.DictReader((root / f'fold_{fold}' / 'best_predictions.csv').open()):
            assert cohort[row['SUB_ID']] == int(row['label'])
            rows.append({**row, 'fold': fold})
    assert len(rows) == len({r['SUB_ID'] for r in rows}) == 223
    with (root.parent / 'oof_predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
    y = [int(r['label']) for r in rows]
    pred = [int(r['prediction']) for r in rows]
    previous = read(Path(plan['previous_c_result']) / 'evaluation.json')
    summary = {'arm': spec['arm'], 'seed': spec['seed'], 'sampling_ratio': spec['sampling_ratio'], 'completed_folds': 10,
               'fold_mean': evaluation['fold_mean'],
               'fold_std': {k: statistics.stdev(f[k] for f in evaluation['folds']) for k in evaluation['fold_mean']},
               'pooled_subject_metrics': {'n': 223, 'accuracy': float(accuracy_score(y, pred)), 'f1_als': float(f1_score(y, pred)),
                                          'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
                                          'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist()},
               'previous_75_seed0_fold_mean': previous['fold_mean'], 'budget': '200completeepochs/fold,10warmup,eval5epochs',
               'limitation': 'Exploratory internalCV; validation selects checkpoints. Prior seed0 run used1600updates,so differences mix seed and trainingbudget.'}
    write(root.parent / 'summary.json', summary)
    return summary


def run(code, arm):
    plan = read(code / 'plan.json')
    folder = code / arm
    spec = read(folder / 'manifest.json')
    root = Path(spec['result_root']).parent
    logs = Path(spec['log_root'])
    gpu = spec['gpus'][0]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')

    def status(**entry):
        entry.update(pid=os.getpid(), arm=arm, gpu=gpu, updated_unix=time.time())
        write(root / 'job_status.json', entry)
        print('STATUS', json.dumps(entry), flush=True)

    def child(stage, args, environment):
        path = logs / (stage + '.log')
        with path.open('x') as stream:
            p = subprocess.Popen([sys.executable, '-u'] + args, cwd=folder, env=environment,
                                 stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            status(status=stage, child_pid=p.pid, log=str(path))
            rc = p.wait()
        if rc:
            raise RuntimeError(f'{stage} failed with code {rc}; see {path}')

    try:
        assert read(folder / 'cpu_preflight.json')['status'] == 'passed'
        assert hashlib.sha256(Path(spec['subject_csv']).read_bytes()).hexdigest() == spec['subject_csv_sha256']
        assert hashlib.sha256(Path(spec['config']).read_bytes()).hexdigest() == spec['config_sha256']
        for name, digest in spec['code_sha256'].items():
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
        guard = root / 'launch_guard.json'
        assert not guard.exists(), 'Refusing a duplicate launch'
        write(guard, {'pid': os.getpid(), 'time_unix': time.time()})
        if spec['sampling_ratio'] == .6:
            deadline = time.time() + 12 * 3600
            marker = Path(spec['data_root']) / 'preparation_complete.json'
            while not marker.exists():
                pid = plan['adopted_preparation_pid']
                proc = Path(f'/proc/{pid}/cmdline')
                command = proc.read_bytes().replace(b'\\0', b' ').decode() if proc.exists() else ''
                if plan['preparation_script'] not in command:
                    raise RuntimeError('Existing input preparation ended without passing completion marker; inspect old preparation log')
                status(status='waiting_for_existing_input_preparation', child_pid=pid)
                if time.time() > deadline:
                    raise RuntimeError('12hour preparation wait limit')
                time.sleep(15)
        complete = read(Path(spec['data_root']) / 'preparation_complete.json')
        assert complete['status'] == 'passed' and complete['subjects'] == 223 and complete['images_total'] == 22077
        started = time.time()
        while True:
            data = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
            free = {int(x.split(',')[0]): int(x.split(',')[1]) for x in data.splitlines()}
            if free[gpu] >= 21000:
                break
            status(status='waiting_for_gpu', free_mib=free[gpu])
            if time.time() - started > 12 * 3600:
                raise RuntimeError('12hour GPU wait limit')
            time.sleep(30)
        child('smoke', [str(folder / 'train.py'), '--manifest', str(folder / 'manifest.json'), '--smoke'], env)
        proof = read(Path(spec['preflight_root']) / 'smoke_pass.json')
        assert proof['status'] == 'passed' and proof['updates'] == 4 and proof['samples_seen'] == 71
        assert proof['partial_batch'] == 11 and proof['validation']['n'] == 23
        child('training', [str(folder / 'train.py'), '--manifest', str(folder / 'manifest.json')], env)
        summary = summarize(spec, plan)
        status(status='completed', completed_folds=10, summary=str(root / 'summary.json'))
        print('COMPLETE', json.dumps(summary), flush=True)
        arms = {}
        for candidate in ['stream75_seed1', 'stream60_seed1']:
            path = Path(plan['result_root']) / candidate / 'summary.json'
            if path.exists():
                arms[candidate] = read(path)
        comparison = {'arms': arms, 'completed_arms': list(arms), 'plan': plan}
        if len(arms) == 2:
            comparison['seed1_60_minus75'] = {k: arms['stream60_seed1']['fold_mean'][k] - v
                                             for k, v in arms['stream75_seed1']['fold_mean'].items()}
        write(Path(plan['result_root']) / 'comparison.json', comparison)
    except Exception as error:
        traceback.print_exc()
        status(status='failed', error=repr(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['stream75_seed1', 'stream60_seed1'], required=True)
    args = parser.parse_args()
    run(Path(__file__).resolve().parent, args.arm)

