"""GPU hyperparameter check for the CNN-BiLSTM, judged on validation data only
(mean MAE over the validation segments of the training VM + 30 unseen VMs).
Single network per configuration; the winner is then trained as the 3-seed model."""
import sys, json, time
sys.path.insert(0, '<repo>')
import numpy as np
import model.lstm_model as L
from model.training import training_pool
from data.bitbrains_loader import list_vms, load_vm
from model.data_split import split_bounds
from model.forecast_eval import forecast_origins, targets

OUT = '<repo>/models_staging/tune'
CONFIGS = {
    'base':          {},
    'h128':          {'HIDDEN_SIZE': 128},
    'h128_lr5e-4':   {'HIDDEN_SIZE': 128, 'LR': 5e-4, 'PATIENCE': 12, 'EPOCHS': 100},
    'h96_drop0.3':   {'HIDDEN_SIZE': 96, 'DROPOUT': 0.3},
    'h64_drop0.1':   {'DROPOUT': 0.1},
    'batch512':      {'BATCH_SIZE': 512, 'LR': 2e-3},
}
DEFAULTS = {k: getattr(L, k) for k in ('HIDDEN_SIZE', 'LR', 'PATIENCE', 'EPOCHS', 'DROPOUT', 'BATCH_SIZE')}
vms = ['primary'] + list_vms()
tr, va = training_pool()
results = []
for name, cfg in CONFIGS.items():
    for k, v in {**DEFAULTS, **cfg}.items():
        setattr(L, k, v)
    t0 = time.time()
    m = L.LSTMForecaster(hidden=L.HIDDEN_SIZE, n_seeds=1)
    info = m.fit(tr, va, verbose=False)
    maes = []
    for vm in vms:
        d = load_vm(vm); s, e = split_bounds(len(d))['val']
        o = forecast_origins(len(d), s, e, 3); a = targets(d, o); p = m.predict_batch(d, o)
        maes.append(np.mean([np.abs(p[..., i] - a[..., i]).mean() for i in range(4)]))
    r = {'name': name, 'config': cfg, 'val_mae': round(float(np.mean(maes)), 4),
         'best_epoch': info['best_epoch'], 'seconds': round(time.time() - t0), 'train_vms': info['train_vms']}
    results.append(r); print(r, flush=True)
    json.dump(results, open(f'{OUT}/gpu_results.json', 'w'), indent=1)
best = min(results, key=lambda r: r['val_mae'])
print('BEST', best)
