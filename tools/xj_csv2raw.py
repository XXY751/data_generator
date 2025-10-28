import os,mne,csv
from os.path import join
import mne
import numpy as np
import matplotlib.pyplot as plt
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

def checkChn(dsubj):
    dinfo = join(dsubj, 'info.ini')
    nchn = 0
    with open(dinfo, 'r') as f:
        cinfo = csv.reader(f)
        for cc in cinfo:
            c = cc[0]
            if 'C3' in c:
                assert c[0] == '3'
                nchn += 1
            if 'C4' in c:
                assert c[0] == '4'
                nchn += 1
            if 'EOG1' in c:
                assert c[0] == '9'
                nchn += 1
            if 'EOG2' in c:
                assert c[:2] == '10'
                nchn +=1
            if 'EMG' in c:
                assert c[:2] == '11'
                nchn +=1
    assert nchn == 5

def csv_to_raw(dataPath = r'D:\小崔整理的西京数据\西京-之前可以分析\精分\00008_田波_8.1225H\data.csv', annoPath = None):
    dataFolder = dataPath[:-8]
    channel_number = [3,4,9,10,11]
    checkChn(dataFolder)
    csvName = annoPath if annoPath else join(dataFolder, 'data.csv') 
    # c3,c4,e1,e2,emg
    with open(csvName, 'r') as f:
        lines = f.readlines()
    data = np.empty([len(lines), 5])
    for i in range(len(lines)):  
        line = lines[i].strip().split(',')
        for j in range(len(channel_number)):
            data[i][j] = float(line[channel_number[j] - 1]) / 10
    # data: [len_raw, 5]
    data = data.swapaxes(0,1)

    info = mne.create_info(
        ch_names=['C3', 'C4', 'EOG1', 'EOG2', 'EMG'],
        ch_types=['eeg', 'eeg', 'eog', 'eog', 'emg'],
        sfreq=100
    )
    """
    利用mne.io.RawArray类创建Raw对象
    """
    custom_raw = mne.io.RawArray(data, info)
    return custom_raw


if __name__ == '__main__':
    csv_to_raw()