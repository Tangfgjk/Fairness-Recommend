"""Read-only six-stage diagnostics over frozen artifacts; never trains or infers."""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from debias.io import DATASETS, digest, read_json, sha256, write_json
from exploratory_bias.core import Settings
from exploratory_bias.evidence import load_evidence
from exploratory_bias.experiments import STAGES, FUNCTIONS
from exploratory_bias.report import stage_report, suite_report

OUTPUT_ROOT = ROOT / 'runs/探索性实验'
DEFAULT_RUN_ID = 'bias_origin_amplification_seed2024_20261027'


def analysis_hash():
    files = sorted((ROOT/'exploratory_bias').glob('*.py')) + [Path(__file__)]
    return digest({p.relative_to(ROOT).as_posix(): sha256(p) for p in files})


def immutable_json(path, value):
    if path.exists():
        if digest(read_json(path)) != digest(value):
            raise ValueError(f'Contract changed; use a new --run-id: {path}')
    else:
        write_json(path, value)


def validate_sources(sources):
    for name, expected in sources.items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or sha256(path) != expected:
            raise ValueError(f'Input changed during analysis: {path}')


def completed(path, contract_hash=None):
    marker = path/'stage_complete.json'
    if not marker.exists():
        return False
    receipt = read_json(marker)
    if contract_hash is not None and receipt['contract_hash'] != contract_hash:
        raise ValueError(f'Stage contract changed: {path}; use a new --run-id')
    if not receipt.get('outputs'):
        raise ValueError(f'Empty stage receipt: {path}')
    for name, expected in receipt['outputs'].items():
        file = (path/name).resolve()
        if not file.is_relative_to(path.resolve()) or not file.is_file() or sha256(file) != expected:
            raise ValueError(f'Completed output changed: {file}; preserve it and use a new --run-id')
    return True


def run_stage(evidence, settings, path, stage, code_hash):
    contract = {'version':'exploratory_bias_v1', 'stage':stage, 'settings':settings.validate(),
                'analysis_source_hash':code_hash, 'sources':evidence.sources,
                'evidence':evidence.provenance, 'training':False, 'model_forward':False}
    path.mkdir(parents=True, exist_ok=True)
    contract_hash = digest(contract)
    immutable_json(path/'stage_config.json', contract)
    if completed(path, contract_hash):
        print(f'  skip verified complete stage: {path.name}', flush=True)
        return
    start = time.perf_counter()
    FUNCTIONS[stage](evidence, settings, path)
    stage_report(stage, path, evidence.ctx.name)
    validate_sources(evidence.sources)
    outputs = {p.relative_to(path).as_posix():sha256(p) for p in sorted(path.rglob('*'))
               if p.is_file() and p.name != 'stage_complete.json'}
    write_json(path/'stage_complete.json', {'contract_hash':contract_hash, 'outputs':outputs,
        'elapsed_seconds':time.perf_counter()-start, 'training':False, 'model_forward':False,
        'completed_at_UTC':datetime.now(timezone.utc).isoformat()})


def overview(root):
    receipts = []
    for dataset in DATASETS:
        for stage, (folder, _) in STAGES.items():
            path = root/dataset/folder
            receipts.append({'dataset':dataset, 'experiment':stage,
                'directory':f'{dataset}/{folder}', 'complete':completed(path)})
    suite_report(root, DATASETS, receipts)
    write_json(root/'report_manifest.json', {'stages':receipts,
        'complete_stages':sum(r['complete'] for r in receipts), 'total_stages':len(receipts),
        'all_18_complete':all(r['complete'] for r in receipts),
        'training':False, 'model_forward':False})
    return receipts


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('plan','run','report'), default='plan')
    p.add_argument('--datasets', default=','.join(DATASETS))
    p.add_argument('--experiments', default='1,2,3,4,5,6')
    p.add_argument('--run-id', default=DEFAULT_RUN_ID)
    p.add_argument('--bootstrap-repeats', type=int, default=200)
    p.add_argument('--alternative-repeats', type=int, default=20)
    p.add_argument('--merit-root', type=Path, default=ROOT/'runs/merit_frequency_20261022')
    p.add_argument('--maed-root', type=Path, default=ROOT/'runs/maed_controlled_monitored_seed2024_20261023')
    p.add_argument('--compgcn-root', type=Path, default=ROOT/'runs/maed_v2_semantic_compgcn_seed2024_20261024_provenance')
    args = p.parse_args()
    args.datasets = list(dict.fromkeys(x.strip() for x in args.datasets.split(',') if x.strip()))
    args.experiments = list(dict.fromkeys(int(x) for x in args.experiments.split(',')))
    if not args.datasets or any(x not in DATASETS for x in args.datasets):
        p.error('Unknown/empty dataset list')
    if not args.experiments or any(x not in STAGES for x in args.experiments):
        p.error('Experiments must be within 1..6')
    if not args.run_id or args.run_id in ('.','..') or any(c in args.run_id for c in '/\\:<>"|?*'):
        p.error('run-id must be a single valid directory name')
    for name in ('merit_root','maed_root','compgcn_root'):
        path = getattr(args,name).resolve()
        if not path.is_relative_to(ROOT):
            p.error('All artifact roots must be inside this project')
        setattr(args,name,path)
    return args


def main():
    args = parse_args()
    settings = Settings(bootstrap_repeats=args.bootstrap_repeats, alternative_repeats=args.alternative_repeats)
    settings.validate()
    root = (OUTPUT_ROOT/args.run_id).resolve()
    if not root.is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError('Output must remain in runs/探索性实验')
    print('No training; no checkpoint loading; no model forward. Cached score analysis only.', flush=True)
    print(f'Output: {root}', flush=True)
    if args.stage == 'plan':
        for dataset in args.datasets:
            for i in args.experiments:
                print(f'{dataset} / {i}: {STAGES[i][1]}', flush=True)
        print('Plan only: did not load datasets, scores or create outputs.', flush=True)
        return
    if args.stage == 'report':
        if not (root/'protocol.json').is_file():
            raise FileNotFoundError('No analysis protocol; first use --stage run')
        overview(root)
        print(root/'index.html')
        return
    protocol = {'version':'exploratory_bias_v1', 'settings':settings.validate(),
        'analysis_source_hash':analysis_hash(), 'datasets':list(DATASETS),
        'experiments':list(STAGES), 'artifact_roots':{k:str(getattr(args,k)) for k in ('merit_root','maed_root','compgcn_root')},
        'training':False, 'model_forward':False, 'seed2024_only':True}
    root.mkdir(parents=True, exist_ok=True)
    immutable_json(root/'protocol.json', protocol)
    total = len(args.datasets)*len(args.experiments); done = 0
    try:
        for dataset in args.datasets:
            print(f'Validate frozen inputs: {dataset}', flush=True)
            evidence = load_evidence(dataset,args.merit_root,args.maed_root,args.compgcn_root)
            immutable_json(root/dataset/'evidence.json', {'sources':evidence.sources,
                'provenance':evidence.provenance, 'train_students':len(evidence.ctx.train),
                'test_students':len(evidence.ctx.test), 'items':len(evidence.ctx.q)})
            for stage in args.experiments:
                print(f'[{done+1}/{total}] {dataset} / {STAGES[stage][1]}', flush=True)
                run_stage(evidence,settings,root/dataset/STAGES[stage][0],stage,protocol['analysis_source_hash'])
                done += 1
        receipts = overview(root)
        write_json(root/'last_invocation.json', {'datasets':args.datasets,'experiments':args.experiments,
            'requested_complete':True,'requested_stages':total,'complete_stages':sum(r['complete'] for r in receipts)})
    except BaseException as exc:
        write_json(root/'last_invocation.json', {'datasets':args.datasets,'experiments':args.experiments,
            'requested_complete':False,'requested_stages':total,'verified_stages_this_invocation':done,
            'error':str(exc),'resume':'Rerun the same command; incomplete stage is recomputed.'})
        raise
    print(f'Complete. Open: {root / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
