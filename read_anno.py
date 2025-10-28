# import pandas as pd
# from mne.io import concatenate_raws, read_raw_edf

from datetime import datetime, time
import numpy as np
epsilon = 0.0001

dic = {'?':5, 'W':0, '1':1, '2':2, '3':3, '4':3, 'R':4}
dic2 = {'5':4, '0':0, '1':1, '2':2, '3':3, '4':3, '9':5, '6':5}


def saf(path = "D:\\SLEEP\\MASS\\SS1/01-01-0053.saf"):
    anno = []
    with open(path,'rb') as f:
        lines = f.readlines()
        string = lines[0].decode()

        i = string.find('Sleep stage')
        while i!=-1:
            string = string[i+12:]
            anno.append (string[0])
            i = string.find('Sleep stage')
    
    anno = [dic[a] for a in anno]
    return anno

def mass_txt(path = r"I:\sleepdata\MASS13\01-01-0001 Base_annotations.txt"):
    with open(path, 'r') as f:
        lines = f.readlines()
    assert lines[0].strip() == 'Onset,Duration,Annotation'
    anno = []
    startTime, lastTime = -1, -1.
    for line in lines[1:]:
        line = line.strip()
        if line != []:
            onset, duration, ann = line.split(',')
            if 'stage' not in ann:
                continue
            assert float(duration) == 30.
            if lastTime > 0:
                assert abs(float(onset) - lastTime - 30) < 1e-1
                lastTime = float(onset)
            if ann[12] not in dic:
                anno.append(5)
            else:
                anno.append(dic[ann[12]])
            if startTime < 0:
                startTime = lastTime = float(onset)
            
    return anno, startTime

def xml(path = "D:/SLEEP/shhs/polysomnography/annotations-events-profusion/shhs1/shhs1-200101-profusion.xml"):
    import xml.etree.ElementTree as ET
    anno = []
    tree = ET.ElementTree(file= path)
    root = tree.getroot()
    sleepStages = root.find('SleepStages')
    stages = sleepStages.findall('SleepStage')
    for stage in stages:
        s = stage.text
        anno.append(dic2[s])
    return anno 

def saf2txt_mass(path = "D:\\SLEEP\\MASS\\SS3/01-03-0043.saf"):
    anno = []
    with open(path,'rb') as f:
        lines = f.readlines()
        string = lines[0].decode()

        i = string.find('Sleep stage')
        while i!=-1:
            # got a sleep stage
            j = i
            while j>0 and string[j]!='\x00': j-=1
            stageInfo = string[j+1:i+13]
            s = stageInfo[:stageInfo.find('\x15')] + ',' + stageInfo[stageInfo.find('\x15')+1 : stageInfo.find('\x14')] + ',' + stageInfo[stageInfo.find('\x14')+1:]
            with open('saf2txt.txt', 'a') as ff:
                ff.write(s + '\n')
            string = string[i+13:]
            i = string.find('Sleep stage')

def eannot(path = 'I:\sleepdata\mnc\z_labels\ssc_7186_1-nsrr.eannot'):
    stage_dict = {'wake':0, 'N1':1, 'Nwake':1, 'N2':2, 'N3':3, 'N4':3, 'REM':4, 'unscored':5, '9':5, ' ':5, '8':2, 'NN1':1, 'NN2':2, 'NN3':3, 'NaN':5}
    with open(path, 'r') as f:
        lines = f.readlines()
    anno = []
    for line in lines:
        line=line.strip('\n')
        if len(line)>0:
            assert line in stage_dict
            anno += [stage_dict[line]]
    # compare to its label formated by 'luna_xml'
    anno_cmp = luna_xml(path.replace('eannot','xml'))
    assert anno == anno_cmp
    return anno

def stages_csv(path = r'L:\sleepdata\stages\new\labels\BOGN00001.csv', edfSecond = 19 * 3600 + 58 * 60 + 55):
    edf = edfSecond
    ann_dict = {' Wake':0, ' Stage1':1, ' Stage2':2, ' Stage3':3, ' REM':4, ' STAGE4':3, ' UnknownStage':5}
    ann = []
    prevStage = prevTime = prevDuration = offset = -1

    firstFlag = False
    with open(path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        raw = line.strip().split(',') 
        if len(raw) < 3:
            continue
        if raw[2] not in ann_dict:
            continue
        
        h, m, s = raw[0].split(':')
        now = int(h) * 3600 + int(m) * 60 + int(s)
        
        diff = now - prevTime if now - prevTime >= 0 else now - prevTime + 24*3600
        if not firstFlag:
            if ann_dict[raw[2]] == 5:
                continue
            diff = now - edf if now - edf >= 0 else now - edf + 24*3600
            if 'STNF' in path and diff > 20*3600:#####
                continue

            offset = diff
            firstFlag = True
        else:
            if diff % 30 != 0 and float(raw[1]) == 0:
                continue

            # check duration
            assert diff % 30 == 0
            # if prevDuration!=0:
            #     if 'STNF00191' not in path:
            #         assert diff >= prevDuration

            # add one
            ann += [prevStage] * (diff//30)

        prevStage = ann_dict[raw[2]]
        prevTime = now
        prevDuration = int(float(raw[1]))

    # add tail
    ann += [prevStage] * max(prevDuration // 30, 1)
    
    # clip out unknown stage before and after sleep
    known = [i for i in range(len(ann)) if ann[i]!=5]
    ann = ann[known[0]:known[-1]]

    unknown = [i for i in range(len(ann)) if ann[i]==5]
    if 5 in ann:
        print('warning......', len(unknown))

    # assert len(ann)>100
    return ann, offset, len(unknown)
        
def dcsm_ids(path = r"G:\sleepdata\DCSM\tp00c5869f_db8e_4b13_8c20_1a77b1bdc261\hypnogram.ids"):
    stage_dict = {'W':0, 'N1':1, 'N2':2, 'N3':3, 'REM':4}
    with open(path, 'r') as f:
        lines = f.readlines()
    anno = []; last = 0
    for line in lines:
        line=line.strip()
        if line != []:
            onset, duration, ann = line.split(',')
            onset, duration = int(onset), int(duration)
            assert onset == last and duration % 30 == 0
            last += duration
            anno += [stage_dict[ann]] * (duration//30)
    assert last == len(anno) * 30
    return anno

def xj_csv(path = r'D:\小崔整理的西京数据\西京-之前可以分析\精分\00007_王亚东_8.1222H\param.csv'):
    diccsv = {'5':4, '0':0, '1':1, '2':2, '3':3, '4':3}
    anno_second = []
    anno = []
    with open(path, 'r') as f:
        lines = f.readlines()
    anno_second = [diccsv[line.split(',')[15]] for line in lines]
    for i in range(len(anno_second)):
        if i%30==0:
            now = anno_second[i]
            anno.append(now)
        assert anno_second[i] == now
    if len(anno_second)%30 != 0:
        anno = anno[:-1]
    return anno

def luna_xml(path = r'\\192.168.31.100\Data\1_睡眠原始数据\公开数据集\nsrr\mnc\cnc\chc001-nsrr.xml'):
    stage_dict = {'wake':0, 'NREM1':1, 'NREM2':2, 'NREM3':3, 'NREM4':3, 'REM':4, 'unscored':5, '8':2, '9':5, ' ':5, 'NaN':5}
    import xml.etree.ElementTree as ET
    tree = ET.ElementTree(file= path)
    root = tree.getroot()
    ins = root.find('Instances')
    childs = list(ins)
    stages = [stage_dict[c.attrib['class']] for c in childs]
    return stages

def tsv(path = r'H:\nsrr\nchsdb\sleep_data\64_14908.tsv'):
    stage_dict = {'sleep stage w':0, 'sleep stage wake':0, 'sleep stage n1':1, 'sleep stage 1':1 ,'sleep stage n2':2,'sleep stage 2':2, 
                'sleep stage n3':3, 'sleep stage 3':3, 'sleep stage 4':3, 'sleep stage r':4, 'sleep stage rem':4, 'sleep stage ?':5}
    with open(path, 'r') as f:
        lines = f.readlines()[1:]
    onset_anno, lights = [], []
    # 先记录所有stages和lights信息
    for line in lines:
        line=line.strip()
        onset, duration, ann = line.split('\t')
        ann = ann.strip().lower()
        if ann in ('lights off', 'lights on'):
            lights.append(float(onset))
        if ann in stage_dict:
            onset_anno.append([float(onset), float(duration), stage_dict[ann]])

    anno = [onset_anno[0][2]]
    offset = onset_anno[0][0]
    assert len(lights) >= 2
    for oa in onset_anno:
        # 以lights off所在的帧作为第一个anno
        if oa[0] < lights[0]:
            offset = oa[0]
            anno[0] = oa[2]
            continue
        # 开灯则停止记录anno
        if oa[0] > lights[-1]:
            break
        if 30-epsilon < oa[1] < 30+epsilon:
            anno.append(oa[2])   
        else:
            assert oa is onset_anno[-1]

    # if '15937' in path:
    #     print('pause')
    for i in range(len(onset_anno) - 1):
        assert onset_anno[i][1] == 30.

    assert len(anno) > 180
    assert abs(offset - lights[0]) <= 30 or '14314_202' in path
    assert abs(lights[-1] - lights[0] - len(anno) * 30) < 60
    assert np.count_nonzero(np.array(anno)-5) >= len(anno) / 2
    return anno, offset#second

def h5(path = r'H:\DOD\H5\dod-h\0d79f4b1-e74f-5e87-8e42-f9dd7112ada5.h5'):
    import h5py
    f = h5py.File(path)
    return list(f['hypnogram'][:])

def hmc_txt(path = r'I:\sleepdata\hmc\recordings\SN001_sleepscoring.txt'):
    stage_dict = {'sleep stage w':0,  'sleep stage n1':1, 'sleep stage n2':2 ,'sleep stage n3':3,'sleep stage r':4, }
    with open(path, 'r') as f:
        lines = f.readlines()[1:]
    anno = [[]]
    offset = 0
    lightOff = False
    lastOnset = -30
    for line in lines:
        ons, dur, ann = line.split(', ')[2:5]
        if 'lights on' in ann.lower():
            break
        elif 'lights off' in ann.lower():
            lightOff = True
        elif ann.lower() in stage_dict:
            assert float(dur) == 30.
            assert float(ons) == lastOnset + 30.
            if not lightOff:
                anno[0] = stage_dict[ann.lower()]
                offset = float(ons)
            else:
                anno.append(stage_dict[ann.lower()])
            lastOnset = float(ons)
        else:
            pass
    assert len(anno) > 200
    assert offset % 30 == 0
    return anno, offset

def wsc_txt(path = r'H:\nsrr\wsc\polysomnography\wsc-visit3-27863-nsrr.stg.txt'):
    stage_dict = {'0':0, '1':1, '2':2, '3':3, '4':3, '5':4, '7':5, '6':5}
    with open(path, 'r') as f:
        lines = f.readlines()[1:]
    anno = []
    for line in lines:
        _, stg, _ = line.strip().split('\t')
        anno.append(stage_dict[stg])
    # anno.append(5)  # WSC annotation (usually) missing last UNKOWN 
    return anno

def phy_mat(path = r'H:\challenge-2018\training\tr03-0005\tr03-0005-arousal.mat'):
    import h5py
    # check channel
    with open(path.replace('-arousal.mat', '.hea'), 'r') as f:
        lines = f.readlines()
    checkTable = {1:'F3-M2', 2:'F4-M1', 3:'C3-M2', 4:'C4-M1', 5:'O1-M2', 6:'O2-M1', 7:'E1-M2', 8:'Chin1-Chin2'}
    for line in checkTable:
        assert checkTable[line] in lines[line]
        assert 'uV' in lines[line]

    # mat = loadmat(path)
    mat = h5py.File(path, 'r')
    L = mat['data']['sleep_stages']['wake'].shape[1]
    ann_timeline = np.zeros(L) - 1
    ann_timeline += mat['data']['sleep_stages']['wake'][:].reshape(-1) * 1
    ann_timeline += mat['data']['sleep_stages']['nonrem1'][:].reshape(-1) * 2
    ann_timeline += mat['data']['sleep_stages']['nonrem2'][:].reshape(-1) * 3
    ann_timeline += mat['data']['sleep_stages']['nonrem3'][:].reshape(-1) * 4
    ann_timeline += mat['data']['sleep_stages']['rem'][:].reshape(-1) * 5
    ann_timeline += mat['data']['sleep_stages']['undefined'][:].reshape(-1) * 6

    assert not (ann_timeline < 0).any()
    assert not (ann_timeline > 5).any()
    # import matplotlib.pyplot as plt
    # plt.plot(ann_timeline)
    # plt.show()

    # find offset
    for i in range(ann_timeline.shape[0]):
        if int(ann_timeline[i])!=5:
            offset = i
            break
    assert offset + 1

    # get anno
    anno = []
    step = 200 * 30
    for i in range(offset, ann_timeline.shape[0], step):
        stages = ann_timeline[i:i+step]
        if len(stages) != step:
            continue
        stg_set = set(stages.tolist())
        if len(stg_set) == 1:
            anno.append(stg_set.pop())
        elif len(stg_set) == 2:
            a, b = stg_set
            if np.count_nonzero(stages == a) == 1:
                anno.append(b)
            elif np.count_nonzero(stages == b) == 1:
                anno.append(a)
            else:
                assert 0
        else:
            assert 0
    return anno, round(offset / 200)

def main_stages():
    # a,f = stages_csv(r'I:\sleepdata\stages\new\labels\GSBB00004.csv')
    # print(len(a),a)
    # exit()

    dir = r'I:\sleepdata\stages\new\labels'
    import os
    exclude = []
    stage = [0]*6
    for d in os.listdir(r'I:\sleepdata\stages\new\labels'):
        a, f, n = stages_csv(dir + '\\' + d)
        print(len(a))
        if len(a)<500 or len(a) > 1500 or n > (len(a)//100) :
            exclude.append(d)
        else:
            for i in range(len(a)):
                stage[a[i]] += 1
    pass
    print(exclude)

    # remove exclude
    import shutil
    for ex in exclude:
        name = ex[:-4]
        src_edf = 'I:\\sleepdata\\stages\\new\\edfs\\' + name + '.edf'
        src_csv = 'I:\\sleepdata\\stages\\new\\labels\\' + name + '.csv'
        dst = 'I:\\sleepdata\\stages\\new\\exclude\\'
        try:
            shutil.move(src_edf, dst + name + '.edf')
        except:
            pass
        try:
            shutil.move(src_csv, dst + name + '.csv')
        except:
            pass

if __name__ == '__main__':
    wsc_txt()
    from glob import glob
    for txt in glob(r'H:\challenge-2018\training\*\*-arousal.mat'):
        print(txt)
        a,b = phy_mat(txt)
        print(len(a), b)
        
    # a=h5()
    # a = eannot()
    # a = tsv()
    # from glob import glob
    # anns = glob(r'H:\nsrr\nchsdb\Z_include_elder13\*.tsv')
    # length = np.zeros([len(anns)])
    # i=0
    # for a in anns:
    #     print(a) 
    #     ann = tsv(a)
    #     length[i] = len(ann)
    #     i+=1

    print('done!')
