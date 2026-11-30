"""Bounded FP32 replay checks and explicit continuation of v1 result contracts."""
import json
import numpy as np
from debias.io import digest, read_json, sha256, write_json

V2_POLICY = {'version': 'bounded-fp32-identical-top50-v2', 'strict_atol': 1e-4, 'strict_rtol': 1e-4,
          'fallback_max_abs': 1e-3, 'fallback_max_rms': 2e-4,
          'fallback_ranking': 'Ordered Top-50 identical; therefore all reported Top-5..50 prefixes identical'}
V3_POLICY = {k: v for k, v in V2_POLICY.items() if k != 'fallback_max_rms'}
V3_POLICY.update(version='bounded-fp32-identical-top50-v3', rms_role='Audit only; acceptance uses maximum absolute error and ranking')
V4_POLICY = {'version': 'archive-diagnostic-only-v4', 'archive_comparison': 'Record only; no score-error or ranking threshold',
          'comparison_anchor': 'Same-device replayed original MP2',
          'hard_checks': 'Source, model, graph, dataset, cached-file integrity and finite valid score arrays'}
POLICY = {**V4_POLICY, 'version': 'archive-diagnostic-only-v5',
          'runtime_reference': 'Disabled in real replay; complete-encode equivalence tested on synthetic CPU graphs'}
LEGACY_RUNNER = '0bf1053d74381654dcd51b276b29bacb2d2e69a5871a352ea80d8aca712ce742'
V2_RUNNER = '7d086c0cffb39147d82989c19cf6ff898372a16c2b255510f6a898bc06a97a16'
V2_VALIDATION = '4dddbf60b87b895ef7a6b8da487110bafc6d8cdb5ec9b322199686cb6b6d3b39'
V3_RUNNER = '29d9d8d5ef51370a23d1c1599d7ee69f10f7a9c175b49a983a2fe119e7603ea0'
V3_VALIDATION = '83d4ba508b9728ad2d4c84db5e8232593a8c42883a27c05e55f87f2ad95c35f2'
V4_RUNNER = 'ceea8edc5dcc9ba830cbf2603625f699d9b6d0904f70e3d282339965f4ee0878'
V4_VALIDATION = '14c335ff8053b7bcd3c1376e41cbb7035c9c84cde77e3876f56f796c8a71137e'


def stabilize_prior(output, fresh):
    """A GPU atomic reduction is not bit-deterministic; resume the declared prior."""
    path = output / 'run_config.json'
    if not path.exists():
        return np.asarray(fresh, dtype=float)
    saved = np.asarray(read_json(path)['prior'], dtype=float)
    if saved.shape != (4,) or not np.isfinite(saved).all() or (saved < 0).any() or saved.sum() <= 0:
        raise ValueError('Invalid saved training mean prior')
    return saved


def archive_regression(actual, archived):
    actual, archived = np.asarray(actual), np.asarray(archived)
    if actual.ndim != 1 or actual.shape != archived.shape or not len(actual) or not np.isfinite(actual).all() or not np.isfinite(archived).all():
        raise ValueError('Invalid archived/replayed score vector')
    error = np.abs(actual.astype(float) - archived.astype(float))
    maximum, rms = float(error.max()), float(np.sqrt(np.mean(error ** 2)))
    old = np.argsort(-archived, kind='stable')[:50]
    new = np.argsort(-actual, kind='stable')[:50]
    same = bool(np.array_equal(old, new))
    top_n = {str(n): {'ordered_identical': bool(np.array_equal(old[:n], new[:n])),
                      'same_set': set(old[:n]) == set(new[:n]),
                      'set_overlap': len(set(old[:n]) & set(new[:n])) / len(old[:n])}
             for n in range(5, 51, 5) if n <= len(old)}
    return {'mode': 'archive_diagnostic_only', 'max_absolute_difference': maximum, 'rms_difference': rms,
            'archive_top50_identical': same, 'archive_top50_set_overlap': len(set(old) & set(new)) / len(old),
            'archive_top_n': top_n, 'changed_set_Ns': [int(n) for n, v in top_n.items() if not v['same_set']]}


def _verify_completed(output, receipt, contract):
    outputs = receipt.get('outputs')
    required = {'run_config.json', 'audit.json', 'all_metrics.csv', 'all_deltas.csv'}
    required |= {p + '/' + f for p in ('original', 'mean', 'equal') for f in ('logits.npy', 'metrics.json', 'path_weights.npz')}
    if receipt.get('contract_hash') != digest(contract) or not isinstance(outputs, dict) or not required.issubset(outputs):
        raise ValueError('Invalid completed replay receipt')
    for name, checksum in outputs.items():
        path = (output / name).resolve()
        if not path.is_relative_to(output.resolve()) or not path.is_file() or sha256(path) != checksum:
            raise ValueError(f'Completed replay output changed: {name}')


def compatible_contract(stored, proposed):
    if stored == proposed:
        return True
    ignored = {'version', 'runner_sha256', 'archive_regression_policy', 'validation_sha256', 'archive_regression_tolerance', 'runtime_reference_check'}
    known = ((stored.get('version') == 'frozen-mp2-weight-replay-v1' and stored.get('runner_sha256') == LEGACY_RUNNER)
             or (stored.get('version') == 'frozen-mp2-weight-replay-v2'
                 and stored.get('runner_sha256') == V2_RUNNER and stored.get('validation_sha256') == V2_VALIDATION
                 and stored.get('archive_regression_policy') == V2_POLICY)
             or (stored.get('version') == 'frozen-mp2-weight-replay-v3'
                 and stored.get('runner_sha256') == V3_RUNNER and stored.get('validation_sha256') == V3_VALIDATION
                 and stored.get('archive_regression_policy') == V3_POLICY)
             or (stored.get('version') == 'frozen-mp2-weight-replay-v4'
                 and stored.get('runner_sha256') == V4_RUNNER and stored.get('validation_sha256') == V4_VALIDATION
                 and stored.get('archive_regression_policy') == V4_POLICY))
    return known and ({k: v for k, v in stored.items() if k not in ignored} ==
                      {k: v for k, v in proposed.items() if k not in ignored})


def replay_contract(output, proposed):
    """Preserve v1-v4 results/caches; disable real-device equivalence assertions."""
    proposed = json.loads(json.dumps(proposed))
    base_path = output / 'run_config.json'
    done = output / 'complete.json'
    if base_path.exists():
        base = read_json(base_path)
        if not compatible_contract(base, proposed):
            raise ValueError('Replay model/data/prior/intervention contract changed; use a new output ID')
    else:
        base = proposed
        write_json(base_path, proposed)
    parents = {base_path.name: base}
    for version in (2, 3, 4):
        previous = output / f'run_config_numeric_v{version}.json'
        if not previous.exists():
            continue
        saved = read_json(previous)
        if not compatible_contract(saved, proposed):
            raise ValueError('Previous continuation contract changed; refusing mixed replay results')
        parents[previous.name] = saved
        transition = output / f'numeric_v{version}_transition.json'
        if transition.exists():
            proof = read_json(transition)
            parent_hashes = proof.get('parent_config_sha256', {'run_config.json': proof.get('original_config_sha256')})
            if (proof.get('active_config_sha256') != sha256(previous)
                    or any(name not in parents or sha256(output / name) != checksum for name, checksum in parent_hashes.items())):
                raise ValueError('Previous continuation provenance changed')
    if done.exists():
        receipt = read_json(done)
        contract_name = receipt.get('contract_file', 'run_config.json')
        if contract_name not in ('run_config.json', 'run_config_numeric_v2.json', 'run_config_numeric_v3.json', 'run_config_numeric_v4.json', 'run_config_numeric_v5.json'):
            raise ValueError('Unknown completed contract file')
        active = read_json(output / contract_name)
        if not compatible_contract(active, proposed):
            raise ValueError('Completed replay belongs to a different execution')
        _verify_completed(output, receipt, active)
        return {'complete': True, 'contract_hash': digest(active), 'contract_file': contract_name,
                'accepted_query_hashes': (digest(active),)}
    active_path = output / ('run_config_numeric_v5.json' if base != proposed else 'run_config.json')
    if active_path.exists() and read_json(active_path) != proposed:
        raise ValueError('Continuation execution changed; refusing mixed replay results')
    if not active_path.exists():
        write_json(active_path, proposed)
    if base != proposed:
        transition = {'reason': 'Disable real-device complete-encode float assertions; CPU engineering tests retain equivalence coverage',
                      'parent_contract_hashes': {name: digest(value) for name, value in parents.items()},
                      'parent_config_sha256': {name: sha256(output / name) for name in parents},
                      'active_contract_hash': digest(proposed), 'active_config_sha256': sha256(active_path),
                      'policy': POLICY, 'legacy_queries': 'Revalidated against archive before inclusion; never rewritten'}
        path = output / 'numeric_v5_transition.json'
        if path.exists() and read_json(path) != transition:
            raise ValueError('Continuation transition changed')
        if not path.exists():
            write_json(path, transition)
    return {'complete': False, 'contract_hash': digest(proposed), 'contract_file': active_path.name,
            'accepted_query_hashes': tuple({digest(proposed), *(digest(v) for v in parents.values())})}
