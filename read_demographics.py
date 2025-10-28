import os,shutil,csv
import numpy as np

class csvCfgStruct():
    def __init__(self, csvDir, idColumn, sexColumn, ageColumn, 
            headPass = True, sexType = '12', ahiColumn = None, bmiColumn = None, fid2nsrr = 'fid') -> None:
        self.csvDir = csvDir
        self.idColumn = idColumn
        self.sexColumn = sexColumn
        self.ageColumn = ageColumn
        self.headPass = headPass
        self.sexType = sexType
        self.ahiColumn = ahiColumn
        self.bmiColumn = bmiColumn
        self.fid2nsrr = fid2nsrr

class infoStruct(object):
    # def __init__(self, sex=np.nan, age=np.nan, ahi=np.nan, bmi=np.nan):
    def __init__(self, sex=-1, age=-1, ahi=-1, bmi=-1):
        self.sex = sex
        self.age = age
        self.ahi = ahi
        self.bmi = bmi

nsrrCsvCfg = {
    'SHHS1':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\shhs\datasets\shhs1-dataset-0.13.0.csv',
        0, sexColumn = 960, ageColumn = 1209, sexType = '12' , ahiColumn = 1243, bmiColumn=1229, fid2nsrr = 'fid[6:12]'),
    'SHHS2':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\shhs\datasets\shhs2-dataset-0.13.0-utf8.csv',
        0, 1282, 962, sexType = '12', ahiColumn=1244, bmiColumn = 1231, fid2nsrr = 'fid[6:12]'),
    'CCSHS':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\ccshs\datasets\ccshs-trec-dataset-0.3.0.csv',
        0, sexColumn = 2, ageColumn = 3, sexType = 'male', ahiColumn=167, bmiColumn = 32, fid2nsrr = 'fid[11:18]'),
    'SOF':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\sof\datasets\sof-visit-8-dataset-0.6.0-new.csv',
        1085, sexColumn = 1083, ageColumn = 54, sexType = 'female', ahiColumn = 1088, bmiColumn = 53, fid2nsrr = 'fid[12:17]'),
    'CFS':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\cfs\datasets\cfs-visit5-dataset-0.5.0.csv',
        0, sexColumn = 573, ageColumn = 166, sexType = 'male', ahiColumn = 275, bmiColumn = 278, fid2nsrr = 'fid[11:17]'),
    'MROS1':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\mros\datasets\mros-visit1-dataset-0.5.0.csv',
        0, sexColumn = 477, ageColumn = 235, sexType = '21', bmiColumn = 242, fid2nsrr = 'fid[12:18].upper()'),
    'MROS2':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\mros\datasets\mros-visit2-dataset-0.5.0.csv',
        0, sexColumn = 505, ageColumn = 251, sexType = '21', bmiColumn = 262, fid2nsrr = 'fid[12:18].upper()'),
    'MESA':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\mesa\datasets\mesa-sleep-dataset-0.4.0-new.csv',
        0, sexColumn = 3, ageColumn = 5, sexType = 'male', ahiColumn=321, fid2nsrr = 'fid[11:15]'),
    'HPAP1':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\homepap\datasets\homepap-baseline-dataset-0.1.0.csv',
        0, sexColumn = 5, ageColumn = 4, sexType = 'male', ahiColumn=90, bmiColumn=10, fid2nsrr = 'fid[17:24]'),
    'HPAP2':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\homepap\datasets\homepap-baseline-dataset-0.1.0.csv',
        0, sexColumn = 5, ageColumn = 4, sexType = 'male', ahiColumn=90, bmiColumn=10, fid2nsrr = 'fid[18:25]'),
    'STAGES':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\STAGES\datasets\stages-dataset-0.1.0-new.csv',
        2, sexColumn = 5, ageColumn = 4, sexType = 'MF', fid2nsrr = 'fid[:9]'),
    'ABC1':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\abc\datasets\abc-baseline-harmonized-0.4.0.csv',
        0, sexColumn = 4, ageColumn = 2, sexType = 'malefemale', ahiColumn = 8, bmiColumn = 7, fid2nsrr = 'fid[-6:]'),
    'ABC2':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\abc\datasets\abc-month09-dataset-0.4.0.csv',
        0, sexColumn = 5, ageColumn = 92, sexType = '12', ahiColumn = 34, bmiColumn = 15, fid2nsrr = 'fid[-6:]'),
    'ABC3':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\abc\datasets\abc-month18-dataset-0.4.0.csv',
        0, sexColumn = 5, ageColumn = 92, sexType = '12', ahiColumn = 34, bmiColumn = 15, fid2nsrr = 'fid[-6:]'),
    'NCHSDB':csvCfgStruct(r'\\192.168.31.100\Data\13_公开数据集\公开数据集\nsrr\nchsdb\datasets\nchsdb-dataset-harmonized-0.2.0.csv',
        0, sexColumn = 4, ageColumn = 2, sexType = 'malefemale', bmiColumn=7, fid2nsrr = 'fid[:].split("_")[0]'),
    'WSC':csvCfgStruct(r'C:\Users\ASUS\Downloads\wsc-dataset-0.6.0.csv',
        0, sexColumn = 3, ageColumn = 4, sexType = 'MF', ahiColumn=213, bmiColumn=20, fid2nsrr = 'fid[:][11:16]'),
}


class Demographics():
    def __init__(self, dataset = 'SHHS1', infoFile = r'E:\data\filtered_data_128\subjects.info') -> None:
        self.cfg = nsrrCsvCfg[dataset]
        self.id_demographic = {}

        # # read fid in dataset
        # nidInDataset = []
        # with open(infoFile,'r') as f:
        #     lines = f.readlines()[1:]
        # for raw in lines:
        #     id, setname, fid, _, _, _ = raw.split(', ')
        #     if setname == 'ABC': setname += '1' if 'baseline' in fid else '2' if 'month09' in fid else '3'# ABC -> ABC1, 2, 3
        #     if setname == dataset:
        #         nidInDataset.append(eval(self.cfg.fid2nsrr))

        # read demographics from csv
        with open(self.cfg.csvDir, 'r', encoding='utf-8') as f:
            my_csv_row = [r for r in csv.reader(f)]
        if self.cfg.headPass:
            del my_csv_row[0]
        for row in my_csv_row:
            id = row[self.cfg.idColumn]
            # if id not in nidInDataset:
            #     continue
            result = infoStruct()

            # Bsc
            try:
                result.age = float(row[self.cfg.ageColumn])
            except:pass

            try:
                sex = row[self.cfg.sexColumn]
                # sexType
                if self.cfg.sexType == 'MF':
                    sex = 1 if sex == 'M' else 2 if sex == 'F' else -1
                elif self.cfg.sexType == 'malefemale':
                    sex = 1 if sex == 'male' else 2 if sex == 'female' else -1
                else:
                    sex = int(sex)
                    if self.cfg.sexType == 'male':
                        sex = 2 if sex == 0 else 1
                    elif self.cfg.sexType == 'female':
                        sex = 1 if sex == 0 else 2
                    elif self.cfg.sexType == '21':
                        sex = 1 if sex == 2 else 2
                result.sex = sex
            except:pass

            try:result.ahi = float(row[self.cfg.ahiColumn])
            except:pass

            try:result.bmi = float(row[self.cfg.bmiColumn])
            except:pass
            
            # save
            self.id_demographic[id] = result
        
        return

    def read_demographics(self, nsrrId = ''):
        # get csvCfgStruct
        return self.id_demographic[nsrrId]
        