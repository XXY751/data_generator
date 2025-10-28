import os
from tools.plot_data import plot
from tools import *
import numpy as np

from mne import Epochs, pick_types, find_events
from mne.io import concatenate_raws, read_raw_edf
from config import chnNameTable, cfgData

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

EPOCH_SEC_SIZE = 30
stage_dict = {
    "W": 0,
    "N1": 1,
    "N2": 2,
    "N3": 3,
    "REM": 4,
    "UNKNOWN": 5
}


# for STAGES and Unkonwn Cohort only
def getChnNames(rawChns):
    def find_str_in_list(expect: str, chList: list):
        for ch in chList:
            if (expect in ch) and ('SPO2' not in ch):
                return chList.index(ch)
        return None

    # normalized ch names
    rawChns = [s for s in rawChns if 'LEG' not in s]
    rawChns_norm = [''.join(char for char in s if char.isalnum()).upper() for s in rawChns]

    # result
    chnNames = {}
    indRef = True

    # EEG
    for ee in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2']:
        ref_cand = ['M2', 'A2'] if ee[-1] == '3' or ee[-1] == '1' else ['M1', 'A1']
        # with ref first
        index_M = find_str_in_list(ee + ref_cand[0], rawChns_norm)
        index_A = find_str_in_list(ee + ref_cand[1], rawChns_norm)
        if index_M is not None:
            chnNames[ee] = rawChns[index_M]
            indRef = False
        elif index_A is not None:
            chnNames[ee] = rawChns[index_A]
            indRef = False
        else:  # this channel with no ref
            index_EEG = find_str_in_list(ee, rawChns_norm)
            if index_EEG is not None:
                chnNames[ee] = rawChns[index_EEG]
                if indRef:
                    index_A1 = find_str_in_list('A1', rawChns_norm)
                    if index_A1 is not None:
                        chnNames['M2'] = rawChns[index_A1]
                    index_A2 = find_str_in_list('A2', rawChns_norm)
                    if index_A2 is not None:
                        chnNames['M2'] = rawChns[index_A2]
                    index_M1 = find_str_in_list('M1', rawChns_norm)
                    if index_M1 is not None:
                        chnNames['M1'] = rawChns[index_M1]
                    index_M2 = find_str_in_list('M2', rawChns_norm)
                    if index_M2 is not None:
                        chnNames['M2'] = rawChns[index_M2]

    # EOG
    for ee in ['E1', 'E2']:
        ref_cand = ['M', 'A']
        # with ref first
        index_M = find_str_in_list(ee + ref_cand[0], rawChns_norm)
        index_A = find_str_in_list(ee + ref_cand[1], rawChns_norm)
        if index_M is not None:
            chnNames[ee] = rawChns[index_M]
        elif index_A is not None:
            chnNames[ee] = rawChns[index_A]
        else:  # this channel with no ref
            if ee == 'E1':
                default_names = ('E1', 'LOC', 'EOG1', 'EOGL', 'LEOG')
            elif ee == 'E2':
                default_names = ('E2', 'ROC', 'EOG2', 'EOGR', 'REOG')
            for name in default_names:
                index_EOG = find_str_in_list(name, rawChns_norm)
                if index_EOG is not None:
                    chnNames[ee] = rawChns[index_EOG]
                    break

    # EMG
    for emg in ('CHIN1', 'LCHIN', 'CHINL', 'CCHIN', 'CHINC', 'CHIN', 'EMG'):  # NOTE: priority
        index_EMG = find_str_in_list(emg, rawChns_norm)
        if index_EMG is not None:
            chnNames['EMG'] = rawChns[index_EMG]
            break
    # try to find EMGref
    if (index_EMG is not None) and rawChns_norm[index_EMG].count('CHIN') < 2 and rawChns_norm[index_EMG].count(
            'EMG') < 2:
        del rawChns_norm[index_EMG]
        del rawChns[index_EMG]
        for emgref in ('CHIN2', 'CHIN3', 'RCHIN', 'CHINR', 'CHIN'):
            index_EMGref = find_str_in_list(emgref, rawChns_norm)
            if index_EMGref is not None:
                chnNames['EMGref'] = rawChns[index_EMGref]
                break

    return chnNames


def getExpectedChnNames(chnNameTable, rawChns):
    chnNames = {}
    expect = ['F3', 'F4', 'C3', 'C4', 'O1', 'O2', 'E1', 'E2', 'EMG', 'M1', 'M2', 'EMGref']
    for c in expect:
        found = False
        names = chnNameTable[c] if c in chnNameTable else []
        names = [names] if type(names) is str else list(names)
        names.append(c)  # default channel name
        for name in names:
            for rcn in rawChns:
                if name.upper() == rcn.upper():
                    chnNames[c] = rcn;
                    found = True;
                    break
            if found: break
    # del exist ref
    for ref in ('M1', 'M2'):
        if ref in chnNames:
            for c in ('F3', 'F4', 'C3', 'C4', 'O1', 'O2', 'E1', 'E2'):
                if (c in chnNames) and (chnNames[ref] in chnNames[c]):
                    del chnNames[ref]
                    break
    # replace alternative channel if ["F4, C4, O2, EMG"] not exist. BUG: replace ref
    if ('F4' not in chnNames) and ('F3' in chnNames):
        chnNames['F4'] = chnNames['F3']
        del chnNames['F3']
    if ('C4' not in chnNames) and ('C3' in chnNames):
        chnNames['C4'] = chnNames['C3']
        del chnNames['C3']
    if ('O2' not in chnNames) and ('O1' in chnNames):
        chnNames['O2'] = chnNames['O1']
        del chnNames['O1']
    if ('EMG' not in chnNames) and ('EMGref' in chnNames):
        chnNames['EMG'] = chnNames['EMGref']
        del chnNames['EMGref']
    return chnNames


def checkChnValue(data, sampling_rate=100):  # <--- MODIFIED: 128 to 100
    n_except = 0
    d = data.flatten()
    n_epoch = len(d) // (EPOCH_SEC_SIZE * sampling_rate)
    for i in range(n_epoch):
        epoch_data = d[i * EPOCH_SEC_SIZE * sampling_rate:(i + 1) * EPOCH_SEC_SIZE * sampling_rate]
        # 增加检查，防止 epoch_data 为空
        if epoch_data.size == 0:
            continue
        if not 0.2 < np.diff(np.percentile(epoch_data, [25, 75])) < 2e2:
            n_except += 1

    # 增加检查，防止 n_epoch 为 0 导致除零错误
    if n_epoch == 0:
        return 1.0  # 如果没有 epoch，可以认为 "异常率" 为 100%

    return n_except / n_epoch


def read_data(edfName, annName, dataset='SHHS1', sampling_rate=100):  # <--- MODIFIED: 128 to 100
    # load head
    fmt_psg = cfgData[dataset].fmt_psg
    if fmt_psg == '[eE][dD][fF]':
        raw = read_raw_edf(edfName, preload=False, stim_channel=None)
    elif fmt_psg == 'txt':
        raw = csv_to_raw(edfName)
    elif fmt_psg == 'h5':
        raw = h5_to_raw(edfName)
    elif fmt_psg == '[0-9].mat':
        raw = mat_to_raw(edfName)
    print('head ready')
    # exclude PSG < 1.5 hour duration
    if raw.n_times / raw.info['sfreq'] < 3600 * 1.5:
        return None, None

    # get raw Sample Freq and Channel Name
    sfreq = raw.info['sfreq']
    resample = False if sfreq == sampling_rate else True
    print('【signal sampling freq】:', sfreq)
    if chnNameTable[dataset] is not None:
        ch_names_exist = getExpectedChnNames(chnNameTable[dataset], raw.ch_names)
    else:
        ch_names_exist = getChnNames(raw.ch_names)
    # ch_names ready!

    # load raw signal
    if fmt_psg == '[eE][dD][fF]':
        exclude_channel = raw.ch_names
        for cn in set([ch_names_exist[c] for c in ch_names_exist]):
            if cn is not None:
                exclude_channel.remove(cn)
        raw = read_raw_edf(edfName, preload=True, stim_channel=None,
                           exclude=exclude_channel)
    # raw.copy().plot(duration = 30, proj = False, block = True)

    # preprocessing
    X_data = None
    X_order = {'F4': 0, 'C4': 1, 'O2': 2, 'E1': 3, 'E2': 4, 'EMG': 5}
    ch_name_reverse = {ch_names_exist[c]: c for c in ch_names_exist}
    ch_name_alter = {'F4': 'F3', 'C4': 'C3', 'O2': 'O1'}
    # start
    eeg_picks = [ch_names_exist[n] for n in ('F4', 'C4', 'O2', 'M1') if n in ch_names_exist]
    eog_picks = [ch_names_exist[n] for n in ('E1', 'E2', 'M2') if n in ch_names_exist]
    emg_picks = [ch_names_exist[n] for n in ('EMG', 'EMGref') if n in ch_names_exist]
    # missing channel
    if len(eeg_picks) == 0 or len(eog_picks) == 0 or len(emg_picks) == 0:
        return None, None
    if (len(eeg_picks) == 1 and 'M1' in eeg_picks) or (len(eog_picks) == 1 and 'M2' in eog_picks):
        return None, None
    raw_eeg = raw.copy().pick(eeg_picks)
    raw_eog = raw.copy().pick(eog_picks)
    raw_emg = raw.copy().pick(emg_picks)
    if 'M1' in ch_names_exist:
        raw_eeg.set_eeg_reference([ch_names_exist['M1']])
        raw_eeg = raw_eeg.pick(eeg_picks[:-1])
    if 'M2' in ch_names_exist:
        raw_eog.set_eeg_reference([ch_names_exist['M2']])
        raw_eog = raw_eog.pick(eog_picks[:-1])
    if 'EMGref' in ch_names_exist:
        raw_emg.set_eeg_reference([ch_names_exist['EMGref']])
        raw_emg = raw_emg.pick(emg_picks[:-1])
    for r in (raw_eeg, raw_eog, raw_emg):
        assert len(r.ch_names) > 0
        if r.info['sfreq'] > 120:
            r.notch_filter([50, 60])
        if r is not raw_emg:
            r.filter(l_freq=0.3, h_freq=35, method='iir')
        else:
            r.filter(l_freq=10, h_freq=49, method='iir')
        if resample:
            r.resample(sampling_rate)

        # channel by channel check
        for c in r.ch_names:
            c_data, _ = r[c]  # shape: [1, length]
            ################  Unit: Volt to μV  ################
            if (r._orig_units[c] in ('µV', 'mV')) or (np.std(c_data) < 1e-3):
                c_data *= 1e6
            #################### Check Unit ####################
            p = np.percentile(c_data, [5, 25, 75, 95])
            if dataset == 'MESA':
                assert .1 < p[2] - p[1] < 3e3 or p[3] - p[0] < 1
            elif dataset == 'WSC':
                if 1 < p[2] - p[1] < 1e3 or 5e-2 < np.std(c_data) < 3e3 or p[3] - p[0] < 1:
                    pass
            else:
                assert 1 < p[2] - p[1] < 1e3 or 5e-2 < np.std(c_data) < 3e3 or p[3] - p[0] < 1
            ##################### eeg alter ####################
            if (r is raw_eeg) and (ch_name_alter[ch_name_reverse[c]] in ch_names_exist):
                bad_epoch_rate = checkChnValue(c_data, sampling_rate=sampling_rate)  # <-- MODIFIED: pass sampling_rate
                if bad_epoch_rate > 0.1:
                    cname_alter = ch_name_alter[ch_name_reverse[c]]  # F3,C3,O1
                    cname_alter = [ch_names_exist[cname_alter], ch_names_exist['M1']] if 'M1' in ch_names_exist else [
                        ch_names_exist[cname_alter]]
                    r_alter = raw.copy().pick(cname_alter)
                    if 'M1' in ch_names_exist:
                        r_alter.set_eeg_reference([ch_names_exist['M1']])
                        r_alter = r_alter.pick(cname_alter[:-1])
                    if r_alter.info['sfreq'] > 120:
                        r_alter.notch_filter([50, 60])
                    r_alter.filter(l_freq=0.3, h_freq=35, method='iir')
                    if resample:
                        r_alter.resample(sampling_rate)
                    data_alter, _ = r_alter[cname_alter[0]]
                    if (r_alter._orig_units[cname_alter[0]] in ('µV', 'mV')) or (np.std(data_alter) < 1e-3):
                        data_alter *= 1e6
                    bad_alter_rate = checkChnValue(data_alter,
                                                   sampling_rate=sampling_rate)  # <-- MODIFIED: pass sampling_rate
                    if bad_alter_rate < bad_epoch_rate:
                        c_data = data_alter
            ####################### Save #######################
            if X_data is None:
                X_data = np.zeros([c_data.shape[1], 6])
            X_data[:, X_order[ch_name_reverse[c]]] = c_data
    # X_data shape: [length, chn]

    # No anno
    if annName is None or cfgData[dataset].annReader is None:
        # no offset
        n_epochs = len(X_data) // (EPOCH_SEC_SIZE * sampling_rate)
        X_data_slim = X_data[:int(n_epochs * EPOCH_SEC_SIZE * sampling_rate)]
        X = np.asarray(np.split(X_data_slim, n_epochs)).astype(np.float32)

        # <--- MODIFIED: Add transpose for (N, C, T) shape
        X = X.transpose(0, 2, 1)
        return X, None

    # Get anno, shape = [n]
    offset = 0
    if dataset in ('MASS13', 'HMC', 'STAGES', 'NCHSDB', 'PHY'):
        ann, offset = cfgData[dataset].annReader(annName)
    else:
        ann = cfgData[dataset].annReader(annName)

    # reshape X
    X_data = X_data[int(offset * sampling_rate):, :]
    n_epochs = len(X_data) // (EPOCH_SEC_SIZE * sampling_rate)
    X_data_slim = X_data[:int(n_epochs * EPOCH_SEC_SIZE * sampling_rate)]
    X = np.asarray(np.split(X_data_slim, n_epochs)).astype(np.float32)  # Shape: (N, T, C)
    y = np.asarray(ann).astype(np.int32)
    if offset:
        X = X[:len(y)]
        assert n_epochs - len(y) <= 1
    if not len(X) == len(y):
        if dataset == 'WSC' and (abs(len(X) - len(y)) <= 1):
            length = min(len(X), len(y))
            X = X[:length]
            y = y[:length]
        else:
            assert 0

    # ensure label reasonable
    n_stage = 0
    for i in range(5):
        n_stage += 1 if np.where(y == i)[0].shape[0] > 0 else 0  # len(y) != np.sum((y-i).astype(bool)) else 0
    # (anno have greater than 2 stages) AND (unkonwn < 50% epochs)
    if n_stage < 3 or np.where(y == 5)[0].shape[0] >= len(y) / 2:
        print('######  EXCLUDE: %s ######' % (annName))
        return None, None

    # delete ? before and after sleep
    known_idx = np.where(y != stage_dict["UNKNOWN"])[0]
    if len(known_idx) < 5:  # 增加检查，如果已知 epoch 过少则排除
        print('######  EXCLUDE (too few known epochs): %s ######' % (annName))
        return None, None
    # assert len(known_idx)>=5 # (用上面的 if-return 替换)
    start_idx = known_idx[0]
    end_idx = known_idx[-1]
    if start_idx < 0: start_idx = 0
    if end_idx >= len(y): end_idx = len(y) - 1
    select_idx = np.arange(start_idx, end_idx + 1)

    # 保存原始 shape 用于打印
    X_shape_before = X.shape
    y_shape_before = y.shape

    X = X[select_idx]
    y = y[select_idx]
    print(f"Data before selection: {X_shape_before}, {y_shape_before}")

    # <--- MODIFIED: Add transpose for (N, C, T) shape
    # Transpose from (N, T, C) to (N, C, T)
    X = X.transpose(0, 2, 1)

    print(f"Data shape (transposed to N, C, T): {X.shape}, {y.shape}")

    return X, y


if __name__ == "__main__":
    # read_data(edfName=r'I:\sleepdata\mnc\ssc\ssc_4463_1-nsrr.edf',
    #         annName=r'I:\sleepdata\mnc\ssc\ssc_4463_1-nsrr.eannot',
    #         dataset='MNC')
    read_data(r'H:\nsrr\nchsdb\Z_include_elder13\25_10579.edf',
              None,
              'NCHSDB')