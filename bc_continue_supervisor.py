"""Adopt the already-running B trainer and run C after audited input preparation."""
from pathlib import Path
import json, os, subprocess, sys, time, traceback
import supervisor as engine


def process_command(pid):
    try:
        return Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    except FileNotFoundError:
        return ''


if __name__ == '__main__':
    handoff = engine.read(engine.CODE / 'handoff.json')
    adopted = handoff['b_trainer_pid']
    expected = str(engine.CODE / 'B_ffn2/train.py')
    assert expected in process_command(adopted)
    engine.integrity('B_ffn2')
    engine.integrity('C_stream75')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    prep_log = (engine.LOGS / 'C_prepare_corrected.log').open('x')
    prep = subprocess.Popen([sys.executable, '-u', str(engine.CODE / 'prepare75.py'), '--plan', str(engine.CODE / 'plan.json'), '--workers', '2'],
                            cwd=engine.CODE, env=env, stdin=subprocess.DEVNULL, stdout=prep_log, stderr=subprocess.STDOUT)
    engine.PREP = prep
    engine.write(engine.ROOT / 'controller_handoff.json', {'pid': os.getpid(), 'adopted_b_pid': adopted,
                 'c_preparation_pid': prep.pid, 'old_supervisor_pid': handoff['old_supervisor_pid'],
                 'reason': 'Preserve historical NumPy negative-index semantics and expand all-size reconstruction audit',
                 'started_unix': time.time()})
    engine.status(status='training', arm='B_ffn2', child_pid=adopted, adopted=True, c_preparation_pid=prep.pid,
                  log=str(engine.LOGS / 'B_ffn2/train.log'))
    summaries = {}
    failures = {}
    try:
        while process_command(adopted):
            assert expected in process_command(adopted)
            time.sleep(15)
        spec = engine.integrity('B_ffn2')
        state = engine.read(Path(spec['result_root']) / 'status.json')
        assert state['status'] == 'completed', state
        summaries['B_ffn2'] = engine.summarize('B_ffn2', spec)
    except Exception as error:
        traceback.print_exc()
        failures['B_ffn2'] = repr(error)
        engine.write(engine.ROOT / 'B_ffn2_failure.json', {'error': repr(error), 'time_unix': time.time()})
    try:
        engine.status(status='waiting_for_c_preparation', arm='C_stream75', child_pid=prep.pid)
        if prep.wait():
            raise RuntimeError(f'C preparation failed; see {prep_log.name}')
        summaries['C_stream75'] = engine.run_arm('C_stream75')
    except Exception as error:
        traceback.print_exc()
        failures['C_stream75'] = repr(error)
        engine.write(engine.ROOT / 'C_stream75_failure.json', {'error': repr(error), 'time_unix': time.time()})
    prep_log.close()
    engine.write(engine.ROOT / 'comparison.json', {'baseline': engine.read(Path(engine.PLAN['baseline_result']) / 'evaluation.json')['fold_mean'],
                                                 'arms': summaries, 'failures': failures, 'plan': engine.PLAN})
    engine.status(status='completed' if not failures else 'completed_with_failures', completed_arms=list(summaries),
                  failures=failures, comparison=str(engine.ROOT / 'comparison.json'))
