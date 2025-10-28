from read_anno import *
import matplotlib.pyplot as plt
import numpy as np


ann1 = xml(r'I:\sleepdata\South hospital\copy5\label\符金梅.edf.XML')
ann2 = xml(r'I:\sleepdata\South hospital\copy6\label\符金梅.edf.XML')
print((np.array(ann1)==np.array(ann2)).sum() / len(ann1))

plt.subplot(2,1,1)
plt.plot(ann1)
plt.subplot(2,1,2)
plt.plot(ann2)
plt.show()

