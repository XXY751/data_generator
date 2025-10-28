from datetime import datetime
import os

import numpy as np

from mne import Epochs, pick_types, find_events
from mne.io import concatenate_raws, read_raw_edf

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
from sklearn.preprocessing import robust_scale



stage_dict = {
    "W": 0,
    "N1": 1,
    "N2": 2,
    "N3": 3,
    "REM": 4,
    "UNKNOWN" :5
}

class chnCfgStruct(object):
    def __init__(self, chn, ref, mode = 'strict'):
        self.chn = chn
        self.ref = ref
        self.strict = True if mode == 'strict' else False

channelCfg = {
    'STAGES':chnCfgStruct(chn = (('C3M2','EEG_C3-A2','C3','EEG_C3-A1','C3-M2'), ('C4M1','EEG_C4-A1','C4','EEG_C4-A2','C4-M1'), 
        ('E1M2','EOG_LOC-A2','LOC','L-EOG','E1_(LEOG)','E1','EOG1'), ('E2M2','EOG_ROC-A2','EOG_ROC-A1','ROC','R-EOG','E2_(REOG)','E2','EOG2'),
        ('EMG','CHIN','EMG_Chin','Chin_1','EMG_#1','CHIN1','EMG1')),
        ref = [('M2','A2'), ('M1','A1'), ('M2','A2'), ('M2','A2'), ('Chin_2','EMG_#2','CHIN2','EMG2')],
        mode = 'strict'),
    'MASS13':chnCfgStruct(chn = (('EEG C3-',), ('EEG C4-',), ('EOG Left',), ('EOG Right',), ('EMG Chin',)),
        ref=(None, None, None, None, None),
        mode = 'loose')
}

def getExistChn(nameCfg, rawChnNames, strict = True):
    chnNames = [None]*5
    for i in range(len(nameCfg)):
        if nameCfg[i]:
            found = False
            for name in nameCfg[i]:
                for rcn in rawChnNames:
                    checker = (rcn.upper() == name.upper()) if strict else (name.upper() in rcn.upper()) 
                    if checker:
                        chnNames[i] = rcn;found = True;break
                if found:break
    return chnNames
def delExistRef(ch_names, ref_names):
    for i in range(len(ch_names)):
        if not ref_names[i]:
            continue
        if ref_names[i] in ch_names[i]:
            ref_names[i] = None

EPOCH_SEC_SIZE = 30
def read_data_offset(edfName, annName, dataset = 'STAGES', sampling_rate = 100, format = 'stages'):
    unit = 1 if format == 'stages' else 1e6
    # preload
    raw = read_raw_edf(edfName, preload=False, stim_channel=None)

    # Get anno
    from read_anno import stages_csv, mass_txt
    if format == 'stages':
        meas_date = datetime.utcfromtimestamp(raw.info['meas_date'][0])
        ann, offset_start, _ = stages_csv(annName, edfSecond = meas_date.hour * 3600 + meas_date.minute * 60 + meas_date.second)
    elif format == 'mass':
        ann, offset_start = mass_txt(annName)
    else:
        assert 0
    offset_start = round(offset_start)
    offset_end = offset_start + len(ann) * 30
    offset_start *= sampling_rate
    offset_end *= sampling_rate
    
    # get raw Sample Freq and Channel Name
    sfreq = raw.info['sfreq']
    resample = False if sfreq == sampling_rate else True
    print('【signal sampling freq】:',sfreq)
    ch_names = getExistChn(channelCfg[dataset].chn, raw.ch_names, channelCfg[dataset].strict)
    ref_names = getExistChn(channelCfg[dataset].ref, raw.ch_names, channelCfg[dataset].strict)
    assert None not in ch_names
    delExistRef(ch_names, ref_names)
    # ch_names, ref_names ready!

    # load raw
    exclude_channel = raw.ch_names
    for cn in set(ch_names + ref_names):
        if cn is not None: 
            exclude_channel.remove(cn)
    raw = read_raw_edf(edfName, eog=(ch_names[2], ch_names[3]),
                    preload=True, stim_channel=None, exclude=exclude_channel)
    # raw.copy().plot(duration = 30, proj = False, block = True)    

    
    # preprocessing
    raw_ch_list = []
    for j in range(len(ch_names)):
        # pick channel and set reference
        if ref_names[j] == None:
            raw_chn = raw.copy().pick(ch_names[j])#copy!!!!
        else:
            raw_chn = raw.copy().pick([ch_names[j], ref_names[j]])
            raw_chn.set_eeg_reference(ref_channels=[ref_names[j]])
            raw_chn = raw_chn.pick([ch_names[j]])
        # filter
        if j != 4:
            raw_chn.filter(l_freq = 0.3, h_freq = 35, picks = (ch_names[j]), method='iir')
        else:
            raw_chn.filter(l_freq = 10, h_freq = None, picks = (ch_names[j]), method='iir')
        # resample
        if resample:
            raw_chn.resample(sampling_rate)
        data, _ = raw_chn[:, offset_start:offset_end]    # Unit: Volt to μV
        data *= unit
        data = np.clip(data, -500, 500) 
        data = np.swapaxes(data, 0, 1)
        # data = robust_scale(data)
        raw_ch_list.append(data)
        # raw_chn.copy().plot(duration = 30, proj = False, block = True)    
    for j in range(5 - 1):
        assert raw_ch_list[j].size == raw_ch_list[j+1].size
    raw_ch = np.concatenate(raw_ch_list, axis = 1) 
    assert raw_ch.shape[1]==5 and len(raw_ch.shape) == 2

    # assert len(raw_ch) % (EPOCH_SEC_SIZE * sampling_rate) == 0
    n_epochs = len(raw_ch) // (EPOCH_SEC_SIZE * sampling_rate)
    raw_ch_slim = raw_ch[:int(n_epochs * EPOCH_SEC_SIZE * sampling_rate)]
    x = np.asarray(np.split(raw_ch_slim, n_epochs)).astype(np.float32)
    

    y = np.asarray(ann).astype(np.int32)
    # STAGES 
    assert len(x) == len(y) or 0<len(y) - len(x) < 3
    if len(y) - len(x) < 3:
        y = y[:len(x)]
    
    # delete ? before and after sleep
    nw_idx = np.where(y != stage_dict["UNKNOWN"])[0]
    assert len(nw_idx)>=5
    start_idx = nw_idx[0] 
    end_idx = nw_idx[-1]
    if start_idx < 0: start_idx = 0
    if end_idx >= len(y): end_idx = len(y) - 1
    select_idx = np.arange(start_idx, end_idx+1)
    print("Data before selection: {}, {}".format(x.shape, y.shape))
    x = x[select_idx]
    y = y[select_idx]

    print("Data shape: {}, {}".format(x.shape, y.shape))
    return x, y


if __name__ == "__main__":
    read_data_offset(edfName=r'D:\SLEEP\shhs\polysomnography\edfs\shhs1\shhs1-200001.edf',
            annName=r'D:\SLEEP\shhs\polysomnography\annotations-events-profusion\shhs1\shhs1-200001-profusion.xml',
            dataset='SHHS1')
