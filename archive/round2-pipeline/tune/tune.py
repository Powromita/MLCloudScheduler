"""LSTM hyperparameter check on validation data only (31 evaluation VMs' val segments)."""
import sys, json, time
sys.path.insert(0, '<repo>')
import numpy as np
from joblib import Parallel, delayed
OUT = '<repo>/models_staging/tune'

CONFIGS = {
    'h128':      dict(kw={'hidden': 128}, glob={}),
    'h64_slow':  dict(kw={}, glob={'LR': 5e-4, 'PATIENCE': 15, 'EPOCHS': 100}),
    'h128_slow': dict(kw={'hidden': 128}, glob={'LR': 5e-4, 'PATIENCE': 15, 'EPOCHS': 100}),
}

def run(name):
    import torch; torch.set_num_threads(4)
    import model.lstm_model as L
    for k, v in CONFIGS[name]['glob'].items(): setattr(L, k, v)
    from model.training import training_pool
    from data.bitbrains_loader import list_vms, load_vm
    from model.data_split import split_bounds
    from model.forecast_eval import forecast_origins, targets
    tr, va = training_pool()
    m = L.LSTMForecaster(**CONFIGS[name]['kw']); t0 = time.time()
    info = m.fit(tr, va, verbose=False)
    m.save(f'{OUT}/{name}')
    maes = []
    for vm in ['primary'] + list_vms():
        d = load_vm(vm); s, e = split_bounds(len(d))['val']
        o = forecast_origins(len(d), s, e, 3); a = targets(d, o)
        p = m.predict_batch(d, o)
        maes.append(np.mean([np.abs(p[..., i] - a[..., i]).mean() for i in range(4)]))
    r = {'name': name, 'val_mae': float(np.mean(maes)), 'best_epoch': info['best_epoch'], 'seconds': round(time.time() - t0)}
    json.dump(r, open(f'{OUT}/{name}.json', 'w'))
    return r

res = Parallel(n_jobs=3)(delayed(run)(n) for n in CONFIGS)
json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1)
print(res)
