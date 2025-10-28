import h5py
import numpy as np
import mne

def h5_to_raw(h5name = r'H:\DOD\H5\dod-o\2d01dc34-f36c-562e-b24a-d20dc798fdfc.h5'):
    f = h5py.File(h5name)
    if 'dod-o' in h5name:
        ch_names = ['C3_M2', 'C4_M1', 'F3_M2', 'F4_O2', 'O1_M2', 'O2_M1', 'EOG1', 'EOG2', 'EMG']
        ch_refs =   [None,    None,    None,   'O2_M1',  None,    None,    None,   None,  None]
        ch_types = ['C3','C4','F3','F4','O1','O2','E1','E2','EMG']
    else: 
        ch_names = ['C3_M2', None, 'F3_M2', 'F4_M1', '-FP1_O1', '-FP2_O2', 'EOG1', 'EOG2', 'EMG']
        ch_refs =   [None,   None,   None,   None,   'FP1_M2', 'FP2_M1',  None,   None,  None]
        ch_types = ['C3','F3','F4','O1','O2','E1','E2','EMG']
    
    data = None
    for i in range(9):
        c_type = 'eeg' if i<6 else 'eog' if i<8 else 'emg'
        c_reverse = False
        cname, cref = ch_names[i], ch_refs[i]
        if not cname:
            continue
        if cname[0] == '-':
            c_reverse = True
            cname = cname[1:]
        # read data and ref
        d = f['signals'][c_type][cname][:]
        if c_reverse:
            d = -d
        if cref:
            r = f['signals'][c_type][cref][:]
            d = d - r
        # save data
        if data is None:
            data = d.reshape([1,-1])
        else:
            data = np.concatenate([data, d.reshape([1,-1])])
    # data: [5, len_raw]
    data *= 1e-6        # unit to μV
    info = mne.create_info(
        ch_names = ch_types,
        ch_types = ['eeg'] * len(ch_types) ,
        sfreq=250
    )
    """
    利用mne.io.RawArray类创建Raw对象
    """
    custom_raw = mne.io.RawArray(data, info)
    custom_raw._orig_units = {i:'μV' for i in ch_types}
    return custom_raw

if __name__ == '__main__':
    h5_to_raw()