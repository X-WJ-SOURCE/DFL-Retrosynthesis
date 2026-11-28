"""Original Retro* evaluation loop with per-target atomic checkpoints (outside author source)."""
import logging
import os
import pickle
import random
import time

import numpy as np
import torch

from retro_star.common import (args, prepare_starting_molecules, prepare_mlp,
                               prepare_molstar_planner, smiles_to_fp)
from retro_star.model import ValueMLP
from retro_star.utils import setup_logger


def save_atomic(path, value):
    temporary = path + '.tmp'
    with open(temporary, 'wb') as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def run():
    device = torch.device('cuda' if args.gpu >= 0 else 'cpu')
    starting_mols = prepare_starting_molecules(args.starting_molecules)
    with open(args.test_routes, 'rb') as handle:
        routes = pickle.load(handle)
    logging.info('%d routes extracted from %s loaded', len(routes), args.test_routes)
    one_step = prepare_mlp(args.mlp_templates, args.mlp_model_dump)
    os.makedirs(args.result_folder, exist_ok=True)

    if args.use_value_fn:
        model = ValueMLP(n_layers=args.n_layers, fp_dim=args.fp_dim,
                         latent_dim=args.latent_dim, dropout_rate=0.1,
                         device=device).to(device)
        model_f = '%s/%s' % (args.save_folder, args.value_model)
        logging.info('Loading value nn from %s', model_f)
        model.load_state_dict(torch.load(model_f, map_location=device))
        model.eval()

        def value_fn(mol):
            fp = smiles_to_fp(mol, fp_dim=args.fp_dim).reshape(1, -1)
            fp = torch.FloatTensor(fp).to(device)
            return model(fp).item()
    else:
        value_fn = lambda x: 0.

    plan_handle = prepare_molstar_planner(
        one_step=one_step, value_fn=value_fn, starting_mols=starting_mols,
        expansion_topk=args.expansion_topk, iterations=args.iterations,
        viz=args.viz, viz_dir=args.viz_dir)

    result = {key: [] for key in ('succ', 'cumulated_time', 'iter', 'routes',
                                   'route_costs', 'route_lens')}
    checkpoint_path = os.path.join(args.result_folder, 'checkpoint.pkl')
    final_path = os.path.join(args.result_folder, 'plan.pkl')
    signature = (args.seed, args.iterations, args.expansion_topk,
                 args.use_value_fn, args.test_routes, args.starting_molecules,
                 args.mlp_templates, args.mlp_model_dump, args.value_model)
    if os.path.exists(final_path):
        raise RuntimeError('Final result already exists: ' + final_path)
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'rb') as handle:
            checkpoint = pickle.load(handle)
        if checkpoint['signature'] != signature:
            raise RuntimeError('Checkpoint arguments changed')
        result = checkpoint['result']
        start = len(result['succ'])
        if not all(len(items) == start for items in result.values()) or start > len(routes):
            raise RuntimeError('Invalid checkpoint lengths')
        random.setstate(checkpoint['python_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        logging.info('Resume from target %d/%d', start, len(routes))
        t0 = time.time() - checkpoint['elapsed']
    else:
        start = 0
        t0 = time.time()

    target_limit = int(os.environ.get('CHECKPOINT_TARGET_LIMIT', len(routes)))
    for i in range(start, min(target_limit, len(routes))):
        target_mol = routes[i][0].split('>')[0]
        succ, msg = plan_handle(target_mol, i)
        result['succ'].append(succ)
        elapsed = time.time() - t0
        result['cumulated_time'].append(elapsed)
        result['iter'].append(msg[1])
        result['routes'].append(msg[0])
        if succ:
            result['route_costs'].append(msg[0].total_cost)
            result['route_lens'].append(msg[0].length)
        else:
            result['route_costs'].append(None)
            result['route_lens'].append(None)
        tot_num = i + 1
        tot_succ = np.array(result['succ']).sum()
        avg_time = (time.time() - t0) * 1.0 / tot_num
        avg_iter = np.array(result['iter'], dtype=float).mean()
        logging.info('Succ: %d/%d/%d | avg time: %.2f s | avg iter: %.2f',
                     tot_succ, tot_num, len(routes), avg_time, avg_iter)
        save_atomic(checkpoint_path, {
            'signature': signature, 'result': result, 'elapsed': elapsed,
            'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
            'torch_rng': torch.get_rng_state()})
    if len(result['succ']) == len(routes):
        save_atomic(final_path, result)


if __name__ == '__main__':
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    setup_logger('plan.log')
    run()
