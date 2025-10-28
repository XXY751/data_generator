# data.py (再次修正版 - 修正 NameError)

import os
import random
# from tools.plot_data import plot
# from tools import *
# from read_demographics import Demographics, infoStruct, nsrrCsvCfg
import torch, pickle
from os.path import join, basename, dirname, splitext
from read_data import read_data
# from read_data_offset import read_data_offset # 似乎未使用，注释掉
import numpy as np
from config import cfgData  # 假設 config.py 在可導入的路徑
from glob import glob
import warnings
from tqdm import tqdm
from mne.io import read_raw_edf  # 用於初步掃描
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

READ_DATA_CHANNEL_ORDER = ['F4', 'C4', 'O2', 'E1', 'E2', 'EMG']


# -----------------------------------------------------------------
# 流程: (同上)
# 1. 獲取文件列表和被試ID
# 2. 如果被試數 > max_subjects_to_keep，隨機選擇被試
# 3. 掃描選定被試的文件頭，獲取所有通道名
# 4. 打印通道列表，獲取用戶選擇的通道索引
# 5. 遍歷選定被試的文件:
#    a. 調用 read_data 獲取 (N_epochs, 6, T) 數據
#    a.1. 【新增】过滤掉标签为 5 ("UNKNOWN") 的数据
#    b. 選擇用戶指定的 2 個通道 -> (N_epochs, 2, T)
#    c. 對當前被試數據進行標準化
#    d. 對當前被試數據進行序列化 (num_seq, 20, 2, 3000)
#    e. 迭代保存當前被試的每個序列文件 (修正路徑)
# -----------------------------------------------------------------

def process_and_sequence_dataset(dataset='',
                                 dir_root=r'/data/lijinyang/SleepSLeep/datasets_dir',
                                 seq_len=20,
                                 max_subjects_to_keep=150,
                                 sampling_rate=100):
    """
    處理單個數據集，支持按被試採樣、通道選擇，
    並在處理完每個被試後立即將其序列保存為單獨的 .npy 文件。
    """
    print(f"--- 開始處理數據集: {dataset} ---")

    # --- 文件路徑設置 ---
    dir_out = join(dir_root, dataset)
    dir_seq_base = join(dir_out, 'seq')  # 保存序列文件的基礎目錄
    dir_label_base = join(dir_out, 'labels')  # 保存標籤文件的基礎目錄
    os.makedirs(dir_seq_base, exist_ok=True)
    os.makedirs(dir_label_base, exist_ok=True)  # 確保label目錄也創建
    print(f"輸出根目錄: {dir_out}")

    # --- 獲取 PSG 和 ANNO 文件列表 ---
    try:
        psg_fmt = cfgData[dataset].fmt_psg
        anno_fmt = cfgData[dataset].fmt_anno
        psg_path_pattern = cfgData[dataset].path_psg + '/**/*' + psg_fmt
        anno_path_pattern = cfgData[dataset].path_anno + '/**/*' + anno_fmt if cfgData[dataset].path_anno else None
    except KeyError:
        print(f"錯誤：在 config.py 的 cfgData 中找不到數據集 '{dataset}' 的配置。")
        return
    except AttributeError as e:
        print(f"錯誤：數據集 '{dataset}' 的配置不完整 (缺少 {e})。請檢查 config.py。")
        return

    dir_psgs_all = glob(psg_path_pattern, recursive=True)
    dir_anns_all = glob(anno_path_pattern, recursive=True) if anno_path_pattern else []
    if not dir_psgs_all:
        print(f"錯誤：在 {cfgData[dataset].path_psg} 未找到 PSG 文件 (格式: {psg_fmt})。")
        return

    # --- 文件ID提取 ---
    if dataset in ('DCSM'):
        fileIDs_all = [basename(dirname(e)) for e in dir_psgs_all]
    else:
        fileIDs_all = [splitext(basename(e))[0] for e in dir_psgs_all]
    file_mapping = {fid: psg_path for fid, psg_path in zip(fileIDs_all, dir_psgs_all)}
    num_total_subjects = len(fileIDs_all)
    print(f"找到 {num_total_subjects} 個 PSG 文件 (被試).")

    # === 步驟 2: 如果需要，隨機選擇被試 ===
    selected_fileIDs = fileIDs_all
    selected_dir_psgs = dir_psgs_all
    if num_total_subjects > max_subjects_to_keep:
        print(f"\n--- 步驟 2: 隨機選擇 {max_subjects_to_keep} / {num_total_subjects} 個被試 ---")
        random.seed(42)  # 為了可重複性，設定隨機種子
        selected_fileIDs = random.sample(fileIDs_all, max_subjects_to_keep)
        selected_dir_psgs = [file_mapping[fid] for fid in selected_fileIDs]
        print(f"已選擇 {len(selected_fileIDs)} 個被試進行處理。")
    else:
        print(f"\n--- 步驟 2: 不需要被試採樣 ({num_total_subjects} <= {max_subjects_to_keep}) ---")

    # --- 在這裡定義 subject_dirs_seq 和 subject_dirs_label 字典 ---
    # 這兩個字典包含了每個 *選定* 被試對應的輸出子目錄路徑
    subject_dirs_seq = {fid: join(dir_seq_base, fid) for fid in selected_fileIDs}
    subject_dirs_label = {fid: join(dir_label_base, fid) for fid in selected_fileIDs}

    # 創建所有需要的被試子目錄
    for subj_dir in subject_dirs_seq.values(): os.makedirs(subj_dir, exist_ok=True)
    for subj_dir in subject_dirs_label.values(): os.makedirs(subj_dir, exist_ok=True)
    # --- 定義結束 ---

    # === 步驟 3 & 4: 掃描通道並獲取用戶選擇 ===
    all_available_channels = set()
    valid_psg_files_for_processing = []
    print("\n--- 步驟 3: 掃描選定被試的文件頭信息 ---")
    for psg_filepath in tqdm(selected_dir_psgs, desc="掃描文件頭"):
        try:
            # 僅處理 EDF 格式，其他格式跳過掃描但假設後續能處理
            if psg_fmt == '[eE][dD][fF]' and psg_filepath.lower().endswith('.edf'):
                raw_header = read_raw_edf(psg_filepath, preload=False, stim_channel=None,
                                          verbose='ERROR')  # 減少不必要的 MNE 輸出
                all_available_channels.update(raw_header.ch_names)
                valid_psg_files_for_processing.append(psg_filepath)
            else:
                # 對於非 EDF 文件或格式不匹配的文件，仍加入列表，依賴 read_data 處理
                valid_psg_files_for_processing.append(psg_filepath)
        except Exception as e_scan:
            print(f"  警告: 掃描文件頭失敗 {basename(psg_filepath)}: {e_scan}")

    if not valid_psg_files_for_processing:
        print("錯誤：選定的被試中沒有找到任何可以成功讀取頭文件的 PSG 文件。")
        return
    # 從原始列表中找到有效文件對應的原始索引
    original_indices = [selected_dir_psgs.index(fp) for fp in valid_psg_files_for_processing]
    # 更新 dir_psgs 和 fileIDs 只包含有效且選中的文件
    dir_psgs = valid_psg_files_for_processing
    fileIDs = [selected_fileIDs[i] for i in original_indices]  # 確保 fileIDs 和 dir_psgs 對應
    print(f"\n將處理 {len(dir_psgs)} 個 PSG 文件。")

    print("\n--- 步驟 4: 請選擇要保留的通道 ---")
    print("掃描發現的所有通道名稱 (來自可讀的 EDF 文件):")
    available_channels_list = sorted(list(all_available_channels))
    for idx, name in enumerate(available_channels_list): print(f"  {idx}: {name}")
    print(f"\n  `read_data` 函數內部會嘗試按此順序查找並排列通道: {READ_DATA_CHANNEL_ORDER}")
    print("  請輸入您想保留的 **兩個** 通道的 **標準名稱** (從 **可選標準通道** 列表選擇，用逗號分隔):")
    relevant_channels_to_show = READ_DATA_CHANNEL_ORDER + ['M1', 'M2']  # M1/M2可能被用作參考
    print(f"  可選標準通道: {', '.join(relevant_channels_to_show)}")

    selected_channel_names_std = []
    selected_indices_in_6 = []
    while len(selected_channel_names_std) != 2:
        try:
            user_input = input("請輸入两个标准通道名称 (例如: C4,EMG): ")
            selected_channel_names_std = [name.strip().upper() for name in user_input.split(',')]
            if len(selected_channel_names_std) != 2:
                print("错误：请输入正好两个通道名称，用逗号隔开。")
                continue
            valid_inputs = True
            selected_indices_in_6 = []
            for name in selected_channel_names_std:
                if name not in READ_DATA_CHANNEL_ORDER:
                    print(f"错误：通道名称 '{name}' 不在预期的标准通道列表 {READ_DATA_CHANNEL_ORDER} 中。请重新输入。")
                    valid_inputs = False;
                    selected_channel_names_std = [];
                    break
                else:
                    selected_indices_in_6.append(READ_DATA_CHANNEL_ORDER.index(name))
            if not valid_inputs: continue
        except Exception as e_input:
            print(f"输入处理错误: {e_input}. 请重试.");
            selected_channel_names_std = []
    print(
        f"好的，将选择标准通道: {selected_channel_names_std} (对应索引 {selected_indices_in_6} in {READ_DATA_CHANNEL_ORDER})")

    # === 步驟 5: 遍歷選定被試，處理並立即保存 ===
    total_seq_saved = 0
    print("\n--- 步驟 5: 處理選定被試並保存序列 ---")

    for i in tqdm(range(len(fileIDs)), desc=f"處理 {dataset} (選定被試)"):
        current_fileID = fileIDs[i]
        psg_filepath = dir_psgs[i]

        # 尋找註釋文件 (確保使用 fileIDs_all 來查找索引)
        dir_anno = None
        if cfgData[dataset].path_anno is not None:
            found_anno = False
            try:
                # 獲取當前 fileID 在原始完整列表中的索引
                original_index = fileIDs_all.index(current_fileID)
            except ValueError:
                print(f"  警告：無法在原始文件列表中找到 {current_fileID}，跳過註釋查找。")
                continue  # 如果找不到原始索引，無法安全地查找註釋

            for da in dir_anns_all:
                try:
                    # 使用閉包或字典來傳遞 fileIDs 和索引給 eval
                    local_scope = {'fileIDs': fileIDs_all, 'i': original_index}
                    match_key = eval(cfgData[dataset].fID2annKey, globals(), local_scope)
                except Exception as e_eval:
                    # print(f"  Eval error for {current_fileID} in {basename(da)}: {e_eval}")
                    # 嘗試備選匹配
                    if current_fileID in basename(da):
                        match_key = current_fileID
                    else:
                        continue

                if match_key in da:  # 使用 'in' 進行更寬鬆的匹配
                    dir_anno = da
                    found_anno = True
                    break
            if not found_anno:
                # print(f"  警告：未找到 {current_fileID} 的註釋文件。")
                # 根據需要決定是否跳過，如果標籤是必須的，則 uncomment 下一行
                continue

        # --- a. 調用 read_data ---
        # 返回 (N_epochs, 6, T) 或 None
        try:
            X_subject_raw, y_subject = read_data(psg_filepath, dir_anno, dataset=dataset, sampling_rate=sampling_rate)
        except Exception as e_read:
            print(f"  錯誤: 調用 read_data 處理 {current_fileID} 時失敗: {e_read}")
            continue  # 跳到下一個文件

        if X_subject_raw is None or y_subject is None or X_subject_raw.shape[0] == 0:
            # print(f"  跳過 {current_fileID}: read_data 未返回有效數據.")
            continue
        # print(f"  {current_fileID}: read_data 返回 X={X_subject_raw.shape}, y={y_subject.shape}")

        # --- a.1. 【新增】过滤掉标签为 5 ("UNKNOWN") 的数据 ---
        # 标签 5 代表 "UNKNOWN"
        known_indices = np.where(y_subject != 5)[0]
        if len(known_indices) == 0:
            # print(f"  跳过 {current_fileID}: 过滤 'UNKNOWN' 后没有剩余数据。")
            continue

        X_subject_raw = X_subject_raw[known_indices]
        y_subject = y_subject[known_indices]
        # ---------------------------------------------------

        # --- b. 選擇通道 ---
        try:
            X_subject_selected = X_subject_raw[:, selected_indices_in_6, :]  # (N_epochs, 2, T)
        except IndexError:
            print(
                f"  【錯誤!】通道選擇失敗 (shape={X_subject_raw.shape}, indices={selected_indices_in_6}) for {current_fileID}. 跳過.")
            continue
        # print(f"  {current_fileID}: 通道選擇後 X={X_subject_selected.shape}")

        # --- c. 標準化 (僅當前被試) ---
        N, C, T = X_subject_selected.shape
        if N == 0: continue
        # 增加檢查 T 是否為 3000
        if T != sampling_rate * 30:
            print(
                f"  警告：被試 {current_fileID} 的 epoch 長度 T={T} 不等於預期的 {sampling_rate * 30}。可能影響序列化。跳過此被試。")
            continue
        X_reshaped = X_subject_selected.transpose(0, 2, 1).reshape(-1, C)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_reshaped)
        X_subject_standardized = X_scaled.reshape(N, T, C).transpose(0, 2, 1)

        # --- d. 序列化 (僅當前被試) ---
        num_epochs_subject = X_subject_standardized.shape[0]
        num_seq_subject = num_epochs_subject // seq_len
        if num_seq_subject == 0:
            # print(f"  跳过 {current_fileID}: 过滤后的数据不足一个序列 (需要 {seq_len} 个 epochs, 只有 {num_epochs_subject} 个)。")
            continue

        X_trimmed = X_subject_standardized[:num_seq_subject * seq_len]
        y_trimmed = y_subject[:num_seq_subject * seq_len]
        # 增加維度檢查，確保 reshape 正確
        try:
            X_seq_subject = X_trimmed.reshape(num_seq_subject, seq_len, C, T)  # (num_seq, 20, 2, 3000)
            y_seq_subject = y_trimmed.reshape(num_seq_subject, seq_len)  # (num_seq, 20)
        except ValueError as e_reshape:
            print(
                f"  錯誤: 序列化失敗 for {current_fileID} (N={N}, num_seq={num_seq_subject}, C={C}, T={T}): {e_reshape}")
            continue

        # --- e. 迭代保存當前被試的序列 ---
        subject_seq_dir = subject_dirs_seq[current_fileID]  # 確保 current_fileID 在字典中
        subject_label_dir = subject_dirs_label[current_fileID]
        subject_saved_count = 0
        for seq_idx in range(num_seq_subject):
            current_X_seq = X_seq_subject[seq_idx]  # (20, 2, 3000)
            current_y_seq = y_seq_subject[seq_idx]  # (20,)

            safe_fileID = "".join(c if c.isalnum() else "_" for c in current_fileID)
            seq_filename = f"{safe_fileID}-{seq_idx:04d}.npy"
            label_filename = f"{safe_fileID}-{seq_idx:04d}.npy"

            X_seq_path = join(subject_seq_dir, seq_filename)
            y_seq_path = join(subject_label_dir, label_filename)

            try:
                np.save(X_seq_path, current_X_seq.astype(np.float32))
                np.save(y_seq_path, current_y_seq.astype(np.int64))
                subject_saved_count += 1
            except Exception as e_save:
                print(f"  【錯誤!】保存序列 {seq_idx} (被試 {current_fileID}) 失敗: {e_save}")

        total_seq_saved += subject_saved_count

    print(f"\n數據集 {dataset} 處理完成. 總共保存了 {total_seq_saved} 個序列文件。")


if __name__ == '__main__':
    process_and_sequence_dataset(
        dataset='MNC',
        dir_root=r'/data/lijinyang/SleepSLeep/datasets_dir',
        seq_len=20,
        max_subjects_to_keep=150
    )
    # ... 其他數據集調用 ...
    print('\nAll processing done.')