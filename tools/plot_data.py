import torch
def plot(data_in:torch.Tensor):
    import matplotlib.pyplot as plt

    assert len(data_in.shape) == 2
    if type(data_in) is not torch.Tensor:
        data = torch.from_numpy(data_in).detach().clone()
    else:
        data = data_in.detach().clone()
    if data.shape[0] < 20:
        data = data.swapaxes(0, 1)
    # data shape: [length, chn]

    disp_range = torch.std(data, 0).median().item()
    disp_range = disp_range * 3 * 1.5 # 150% * 3sigma
    disp_pos = 0
    
    n_chn = data.shape[1] 
    for i in range(n_chn):
        plt.plot(data[:, i].flatten()[:] - disp_pos)
        disp_pos += disp_range
    # plt.show()
    return 

if __name__ == '__main__':
    plot(torch.rand(3840, 6))