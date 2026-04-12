
import zipfile

import numpy as np
from scipy.io import loadmat

with zipfile.ZipFile('SynthText.zip') as zd:
    for f in zd.infolist():
        if f.filename.endswith('.mat'):
            with zd.open(f.filename) as fd:
                gd = loadmat(fd)
        elif 'license' in f.filename:
            with zd.open(f.filename) as fd:
                license = fd.read()
        else:
            if f.filename.endswith('8/ballet_106_0.jpg'):
                with zd.open(f.filename) as fd:
                    im = cv2.imdecode(np.frombuffer(fd.read(), np.uint8), 1)