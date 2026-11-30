"""Resume an archived run with its exact verified reference-helper implementation.

Only a reference-helper drift is supported. Training/model/data contracts and
historical files remain exact. The changed working-tree helper is never replaced.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import hashlib
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HELPER = 'scripts/run_graph_causal_debias.py'
DEFAULT_RUN = 'metapath_compgcn_seed2024_20261122'


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def verified_git_source(repository, relative, checksum):
    """Resolve only an exact byte match, never trust a commit label alone."""
    repository = Path(repository)
    if relative != HELPER or not re.fullmatch(r'[0-9a-f]{64}',checksum):
        raise ValueError('Unsupported resume source')
    commits = subprocess.check_output(['git','log','--all','--format=%H','--',relative],cwd=repository,text=True).splitlines()
    for commit in commits:
        if not re.fullmatch(r'[0-9a-f]{40,64}',commit):
            continue
        result = subprocess.run(['git','show',f'{commit}:{relative}'],cwd=repository,capture_output=True)
        if result.returncode == 0 and hashlib.sha256(result.stdout).hexdigest() == checksum:
            return result.stdout,commit
    raise ValueError('Exact archived helper bytes unavailable in local Git history; refusing unsafe resume')


def source_changes(archived, current):
    if archived.get('frozen') != current.get('frozen'):
        raise ValueError('Frozen model source differs; this adapter cannot resume it')
    old,new=archived.get('extension',{}),current.get('extension',{})
    if set(old) != set(new):
        raise ValueError('Training dependency set differs; refusing resume')
    changes={name for name in old if old[name] != new[name]}
    if changes - {HELPER}:
        raise ValueError('Training/scoring dependencies changed: '+', '.join(sorted(changes-{HELPER})))
    return changes


@contextmanager
def archived_dependencies(experiment, archived, repository=ROOT):
    """Run the helper bytes actually hashed by the original training contract."""
    current = experiment.implementation_sources()
    changes = source_changes(archived,current)
    if not changes:
        yield {'mode':'native-exact','effective_sources':archived,
               'disk_sha256':current['extension'][HELPER],
               'executed_sha256':current['extension'][HELPER]}
        return
    content,commit=verified_git_source(repository,HELPER,archived['extension'][HELPER])
    # Verify again at the execution seam, even if a resolver is substituted.
    if hashlib.sha256(content).hexdigest() != archived['extension'][HELPER]:
        raise ValueError('Archived helper byte verification failed')
    path=(Path(repository)/HELPER).resolve()
    disk_hash=current['extension'][HELPER]
    if file_hash(path) != disk_hash:
        raise ValueError('Working helper changed while preparing resume')
    helper=ModuleType('_verified_archived_metapath_helper')
    helper.__file__=str(path)
    helper.__package__='scripts'
    exec(compile(content,f'<verified-git:{commit}:{HELPER}>','exec'),helper.__dict__)
    names=('read_reference','verify_reference_graph','report','sha256')
    previous={name:getattr(experiment,name) for name in names}
    raw_hash=previous['sha256']

    def execution_hash(candidate):
        if Path(candidate).resolve() == path:
            if raw_hash(candidate) != disk_hash:
                raise ValueError('Working helper changed during pinned execution')
            # This is the verified source executing in this process, not an
            # unverified declaration that arbitrary current bytes are compatible.
            return hashlib.sha256(content).hexdigest()
        return raw_hash(candidate)

    try:
        for name in names[:-1]:
            setattr(experiment,name,getattr(helper,name))
        experiment.sha256=execution_hash
        if experiment.implementation_sources() != archived:
            raise ValueError('Effective execution dependencies do not match the archive')
        yield {'mode':'verified-archived-helper','git_commit':commit,'helper':HELPER,
               'disk_sha256':disk_hash,'executed_sha256':hashlib.sha256(content).hexdigest(),
               'effective_sources':archived}
    finally:
        for name,value in previous.items():
            setattr(experiment,name,value)


class CheckOnlyStop(Exception):
    pass


def check_only_run(experiment, folder, kwargs):
    """Use the real run() contract construction and stop before model training."""
    from debias.io import read_json,digest
    import torch
    original=experiment.verify_complete
    result={}

    def inspect(output,contract=None):
        if Path(output).resolve() != Path(folder).resolve():
            raise ValueError('Unexpected run output')
        saved=read_json(Path(output)/'run_config.json')
        if saved != contract:
            differences=[k for k in saved.keys()|contract.keys() if saved.get(k)!=contract.get(k)]
            raise ValueError('Resume contract still differs: '+', '.join(sorted(differences)))
        if original(output,contract):
            result.update(status='completed_verified',epoch=contract['config']['epochs'])
        else:
            path=Path(output)/'last.pt'
            if not path.is_file():
                raise ValueError('Resume checkpoint missing; no fresh training will be substituted')
            checkpoint=torch.load(path,map_location='cpu',weights_only=False)
            if checkpoint.get('contract_hash') != digest(contract):
                raise ValueError('Checkpoint contract mismatch')
            epoch=checkpoint.get('epoch')
            if not isinstance(epoch,int) or not 0<=epoch<=contract['config']['epochs']:
                raise ValueError('Invalid checkpoint epoch')
            if not {'model','optimizer','rng'}.issubset(checkpoint):
                raise ValueError('Checkpoint recovery state incomplete')
            result.update(status='checkpoint_verified',epoch=epoch,next_epoch=epoch+1)
        raise CheckOnlyStop()

    experiment.verify_complete=inspect
    try:
        try:experiment.run(**kwargs)
        except CheckOnlyStop:pass
    finally:
        experiment.verify_complete=original
    if not result:
        raise ValueError('Check-only did not reach the real resume contract')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,choices=('Eedi','algebra2005','XES3G5M-sub-small'))
    parser.add_argument('--arm',choices=('MP0','MP1','MP2'))
    parser.add_argument('--run-id',default=DEFAULT_RUN)
    parser.add_argument('--seed',type=int,default=2024)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id) or not 0<=args.seed<2**32:
        raise ValueError('Invalid run ID/seed')
    from debias.io import read_json,write_json
    experiment=importlib.import_module('metapath_graph.experiment')
    arms=(args.arm,) if args.arm else ('MP0','MP1','MP2')
    root=ROOT/'runs'/args.run_id
    folders={arm:root/args.dataset/arm/f'seed{args.seed}' for arm in arms}
    saved={arm:read_json(folder/'run_config.json') for arm,folder in folders.items()}
    if any(c['sources']!=saved[arms[0]]['sources'] for c in saved.values()):
        raise ValueError('Selected arms have different archived dependencies')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d-%H%M%S-%f')
    audit_path=root/'resume_audits'/f'{args.dataset}_{stamp}.json'
    with archived_dependencies(experiment,saved[arms[0]]['sources']) as proof:
        audit={'entry_sha256':file_hash(__file__),'dataset':args.dataset,'arms':list(arms),
               'check_only':args.check_only,'proof':proof,'runs':{}}
        write_json(audit_path,audit)
        for arm in arms:
            kwargs=dict(dataset=args.dataset,arm=arm,seed=args.seed,device_name=args.device,
                        run_id=args.run_id,neighbors=saved[arm]['neighbors'],stage='run')
            # Inspect every contract/checkpoint before delegating to fit(). This
            # also verifies completed outputs against their original file hashes.
            status=check_only_run(experiment,folders[arm],kwargs)
            audit['runs'][arm]=status
            write_json(audit_path,audit)
            print(f'{args.dataset}/{arm}: {status}',flush=True)
            if not args.check_only:
                experiment.run(**kwargs)
        if file_hash(ROOT/HELPER) != proof.get('disk_sha256',file_hash(ROOT/HELPER)):
            raise ValueError('Working helper changed during resume')
    print('Resume audit:',audit_path,flush=True)


if __name__=='__main__':main()
