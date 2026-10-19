from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np


#构建数据集
class MyDataset(Dataset):
    """按 block_size 非重叠切块。

    数据来自 pack_pretrain_data.py 产出的「扁平 token 流」，
    长度 = n_blocks * block_size + 1 —— 末尾多留 1 个 token，
    专门为了让最后一个样本的 y 也取得到（y 比 x 右移一位）。

    和旧版的区别：不再每隔 64 步取一个窗口（那样每个 token 被训练 4 遍），
    而是每 256 个 token 取一个样本，块与块之间不重叠。
    """

    def __init__(self, data, block_size=256):
        super().__init__()
        self.data = data
        self.block_size = block_size
        # 能切出多少个完整的 (x, y) 对
        self.n_blocks = (len(self.data) - 1) // self.block_size

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, idx):
        # 不用预先算 start_idx 列表：直接按 idx 算偏移，
        # 几十亿 token 时也不会多占几百 MB 内存
        start = idx * self.block_size
        x = self.data[start:start + self.block_size]
        y = self.data[start + 1:start + self.block_size + 1]
        # npy 里存的是 int32，转成 int64 才能喂给 embedding
        return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))


#训练集数据加载器
def create_dataloader(data, batch_size=16, shuffle=True, block_size=256):
    #创建数据集
    dataset = MyDataset(data, block_size)
    #创建数据加载器
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)  # 最后一批不够长度是否舍弃

    return dataloader

#测试集数据加载器
def create_test_dataloader(data, batch_size=16, shuffle=False, block_size=256):
    #创建数据集
    dataset = MyDataset(data, block_size)
    #创建数据加载器
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)  # 最后一批不够长度是否舍弃

    return dataloader

#验证集数据加载器
def create_val_dataloader(data, batch_size=16, shuffle=False, block_size=256):
    #创建数据集
    dataset = MyDataset(data, block_size)
    #创建数据加载器
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)  # 最后一批不够长度是否舍弃

    return dataloader


def test_loader():
    #测试数据加载器（放在函数里，避免 import 的时候就去找文件）
    test_data = np.load("./data/pretrain_test.npy")
    test_dataloader = create_test_dataloader(test_data)
    for idx, (x, y) in enumerate(test_dataloader):
        print(x.shape, y.shape)
        print(x[0, :10], y[0, :10])
        if idx == 1:
            break


if __name__ == '__main__':
    test_loader()
