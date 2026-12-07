#!/usr/bin/env python3
"""One-command, standard-library-only ranking of existing validation hotspots.

Default support: at least one selected input fiber of a DeepWMA tract appears
in the subject's saved compact hotspot. Support is membership, not ALS evidence.
Each CSV has tract blocks ranked by subject count; subjects within each block
are sorted vertically by the saved raw absolute sensitivity sum.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

REGIONS = ('Left', 'Right', 'Commissural')
HEADERS = (
    '纤维束排名', '纤维束名称', '支持subject数', '其中ALS人数', '其中HC人数',
    'subject排名', 'subject', '诊断', '热点绝对贡献', '热点streamline数',
    '占该subject本区域总绝对贡献比例', '占该subject本区域热点贡献比例',
    '总val人数', '支持比例', '该束热点总绝对贡献',
)


def read_csv(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def number(value, name, nonnegative=True):
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise ValueError('Invalid {}: {}'.format(name, value))
    return result


def integer(value, name):
    result = number(value, name)
    if result != int(result):
        raise ValueError('Non-integer {}: {}'.format(name, value))
    return int(result)


def same_float(a, b, context):
    if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError('{}: {} != {}'.format(context, a, b))


def read_subject(folder):
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    sid = summary['subject']
    if sid != folder.name or summary['label'] not in (0, 1):
        raise ValueError('Invalid subject identity/label: {}'.format(folder))
    records = {r['region']: r for r in summary['records']}
    if len(summary['records']) != 3 or set(records) != set(REGIONS):
        raise ValueError('{}: expected all three regions'.format(sid))
    result = {}; seen_fiber_ids = set()
    source_hashes = {str((folder / 'summary.json').relative_to(folder.parent)): hashlib.sha256((folder / 'summary.json').read_bytes()).hexdigest()}
    for region in REGIONS:
        table_path = folder / 'tables' / (region + '_compact_tract_names.csv')
        fiber_path = folder / 'tables' / (region + '_compact_fibers.csv.gz')
        tables = read_csv(table_path); fibers = read_csv(fiber_path)
        if not tables:
            raise ValueError('Empty source table: {}'.format(table_path))
        counts = Counter(); scores = defaultdict(list)
        for row in fibers:
            fid = integer(row['original_fiber_id'], 'original_fiber_id')
            if fid in seen_fiber_ids or row['region'] != region:
                raise ValueError('{}: duplicate fiber or inconsistent region'.format(sid))
            seen_fiber_ids.add(fid)
            absolute = number(row['absolute_full_sensitivity'], 'absolute sensitivity')
            signed = number(row['signed_full_sensitivity'], 'signed sensitivity', False)
            same_float(absolute, abs(signed), '{} fiber {}'.format(sid, fid))
            counts[row['tract_name']] += 1; scores[row['tract_name']].append(absolute)
        total_selected_score = math.fsum(number(r['selected_abs_sensitivity'], 'selected score') for r in tables)
        record = records[region]
        if len(fibers) != integer(record['selected_fibers'], 'selected fibers'):
            raise ValueError('{} {}: fiber count disagrees with saved summary'.format(sid, region))
        names = set(); parsed = []
        for row in tables:
            name = row['tract_name']
            if name in names:
                raise ValueError('{} {}: duplicate tract {}'.format(sid, region, name))
            names.add(name)
            count = integer(row['selected_fibers'], 'selected_fibers')
            eligible = integer(row['eligible_fibers'], 'eligible_fibers')
            score = number(row['selected_abs_sensitivity'], 'selected_abs_sensitivity')
            if count > eligible or count != counts[name]:
                raise ValueError('{} {}: invalid counts for {}'.format(sid, region, name))
            same_float(score, math.fsum(scores[name]), '{} {} {}'.format(sid, region, name))
            same_float(number(row['selection_fraction'], 'selection_fraction'), count / eligible if eligible else 0., 'tract selection fraction')
            share = number(record['retained_original_abs_fiber_sensitivity_share'], 'retained sensitivity share')
            hotspot_fraction = score / total_selected_score if total_selected_score else 0.
            parsed.append(dict(tract_name=name, count=count, score=score, eligible=eligible,
                               hotspot_share=hotspot_fraction, region_share=hotspot_fraction * share,
                               subject=sid, label=summary['label']))
        if set(counts) - names or sum(r['count'] for r in parsed) != len(fibers):
            raise ValueError('{} {}: unmatched tract labels'.format(sid, region))
        if sum(r['eligible'] for r in parsed) != integer(record['eligible_fibers'], 'regional eligible fibers'):
            raise ValueError('{} {}: eligible total mismatch'.format(sid, region))
        result[region] = parsed
        for p in (table_path, fiber_path):
            source_hashes[str(p.relative_to(folder.parent))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return summary, result, source_hashes


def build(root, support_mode='any-hotspot'):
    subject_root = root / 'subjects' if (root / 'subjects').is_dir() else root
    folders = sorted(p.parent for p in subject_root.glob('*/summary.json'))
    if not folders:
        raise ValueError('No subject summary.json files under {}'.format(subject_root))
    subjects = []; data = {}; hashes = {}
    for folder in folders:
        summary, parsed, source_hashes = read_subject(folder)
        if summary['subject'] in data:
            raise ValueError('Duplicate subject {}'.format(summary['subject']))
        subjects.append(summary); data[summary['subject']] = parsed; hashes.update(source_hashes)
    audit_path = root / 'metadata' / 'verification_audit.json'
    if not audit_path.exists(): audit_path = root / 'verification_audit.json'
    if audit_path.exists():
        expected = json.loads(audit_path.read_text(encoding='utf-8')).get('subjects')
        if expected is not None and len(subjects) != expected:
            raise ValueError('Incomplete val cohort: expected {}, found {}'.format(expected, len(subjects)))
    n = len(subjects); n_als = sum(s['label'] for s in subjects); outputs = {}; summaries = {}
    for region in REGIONS:
        by_tract = defaultdict(list); names = set()
        for sid, regions in data.items():
            rows = regions[region]; names.update(r['tract_name'] for r in rows)
            chosen = [r for r in rows if r['count'] > 0]
            if support_mode == 'top1' and chosen:
                chosen = [min(chosen, key=lambda r: (-r['score'], -r['count'], r['tract_name']))]
            for row in chosen: by_tract[row['tract_name']].append(row)
        ordered = sorted(names, key=lambda name: (-len(by_tract[name]), -math.fsum(r['score'] for r in by_tract[name]), name))
        rows_out = []; tract_summary = []
        for rank, name in enumerate(ordered, 1):
            supporters = sorted(by_tract[name], key=lambda r: (-r['score'], -r['count'], r['subject']))
            count = len(supporters); als = sum(r['label'] for r in supporters); score = math.fsum(r['score'] for r in supporters)
            if len({r['subject'] for r in supporters}) != count or not 0 <= als <= count <= n:
                raise ValueError('Duplicate or invalid support count for {}'.format(name))
            tract_summary.append(dict(tract_rank=rank, tract_name=name, support_subjects=count,
                                      ALS_subjects=als, HC_subjects=count-als, total_abs_score=score,
                                      ordered_subjects=[r['subject'] for r in supporters]))
            for subject_rank, row in enumerate(supporters or [None], 1):
                rows_out.append([
                    rank, name, count, als, count-als,
                    subject_rank if row else '', row['subject'] if row else '',
                    ('ALS' if row['label'] else 'HC') if row else '',
                    row['score'] if row else '', row['count'] if row else '',
                    row['region_share'] if row else '', row['hotspot_share'] if row else '',
                    n, count/n, score,
                ])
        outputs[region] = rows_out; summaries[region] = tract_summary
    return outputs, dict(subject_count=n, ALS_subjects=n_als, HC_subjects=n-n_als,
                         subjects=[s['subject'] for s in subjects], support_mode=support_mode,
                         tract_rank_order='support count descending, summed absolute score descending, tract name',
                         subject_rank_order='raw selected absolute score descending, selected fiber count descending, subject ID',
                         regions=summaries, source_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--support-mode', choices=['any-hotspot', 'top1'], default='any-hotspot')
    args = parser.parse_args(); root = args.root.resolve()
    outputs, manifest = build(root, args.support_mode)
    output = args.output_dir.resolve() if args.output_dir else root / 'rankings'
    output.mkdir(parents=True, exist_ok=True)
    for region in REGIONS:
        path = output / (region + '_tract_rankings.csv'); temp = path.with_suffix('.csv.tmp')
        with temp.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f); writer.writerow(HEADERS); writer.writerows(outputs[region])
        temp.replace(path)
        with path.open('r', encoding='utf-8-sig', newline='') as f:
            actual = list(csv.reader(f))
        if len(actual) != len(outputs[region]) + 1 or tuple(actual[0]) != HEADERS:
            raise RuntimeError('CSV readback failed: {}'.format(path))
        print('{}: {} tracts, {} rows -> {}'.format(region, len(manifest['regions'][region]), len(outputs[region]), path))
    (output / 'ranking_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Val subjects: {} (ALS {}, HC {}). Support mode: {}'.format(manifest['subject_count'], manifest['ALS_subjects'], manifest['HC_subjects'], args.support_mode))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        print('ERROR: {}'.format(error), file=sys.stderr)
        sys.exit(1)
