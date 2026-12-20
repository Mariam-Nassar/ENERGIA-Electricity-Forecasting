"""Optional conversion of the trusted original artifacts into inference arrays."""
import io
import json
from pathlib import Path
import zipfile
import h5py
import joblib
import numpy as np

root=Path(__file__).resolve().parent
with zipfile.ZipFile(root/'energia_model.keras') as z:
    layers=json.loads(z.read('config.json'))['config']['layers']
    expected=[('InputLayer',None,None),('Dense',64,'relu'),('Dropout',None,None),
              ('Dense',32,'relu'),('Dropout',None,None),('Dense',1,'linear')]
    assert [(l['class_name'],l['config'].get('units'),l['config'].get('activation')) for l in layers]==expected
    arrays={}
    with h5py.File(io.BytesIO(z.read('model.weights.h5'))) as h:
        for i,name in enumerate(['dense','dense_1','dense_2']):
            arrays[f'W{i}']=h[f'layers/{name}/vars/0'][:]
            arrays[f'b{i}']=h[f'layers/{name}/vars/1'][:]
# Only load the trusted original project scaler. Never accept pickle uploads.
scaler=joblib.load(root/'scaler.joblib')
assert list(scaler.feature_names_in_)==json.loads((root/'feature_names.json').read_text())
arrays.update(mean=scaler.mean_,scale=scaler.scale_)
np.savez_compressed(root/'frozen_parameters.npz',**arrays)
print('Exported original parameters, without training.')
