from scipy.io import loadmat
import numpy as np
import mne

checkTable = {1:'F3-M2', 2:'F4-M1', 3:'C3-M2', 4:'C4-M1', 5:'O1-M2', 6:'O2-M1', 7:'E1-M2', 8:'Chin1-Chin2'}
ch_types = ['F3','F4','C3','C4','O1','O2','E1','EMG']

def mat_to_raw(path = r'H:\challenge-2018\training\tr03-0005\tr03-0005.mat'):
    f = loadmat(path)
    data = f['val']
    data = data[:8, :].astype(float)
    data *= 1e-6        # unit: μV

    info = mne.create_info(
        ch_names = ch_types,
        ch_types = ['eeg']*8,
        sfreq=200
    )
    """
    利用mne.io.RawArray类创建Raw对象
    """
    custom_raw = mne.io.RawArray(data, info)
    custom_raw._orig_units = {i:'μV' for i in ch_types}
    return custom_raw

if __name__ == '__main__':
    mat_to_raw()