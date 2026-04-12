import numpy as np
from torch_geometric.datasets import TUDataset


def get_tudataset_dataset(data_name, data_dir='data/tudataset', split=[8, 1, 1]):
    dataset = TUDataset(root=data_dir, name=data_name)
    dataset.__setattr__('name', data_name)

    def split_dataset(dataset, split):
        split = np.array(split)
        assert (split > 0).all(), 'Assert Error: split ratio should be positive'

        split = split.cumsum() / split.sum()
        idx_valid = int(split[0] * len(dataset))
        idx_test = int(split[1] * len(dataset))

        data_list = []
        for graph_index in range(len(dataset)):
            data = dataset[graph_index]
            data.__setattr__('graph_index', graph_index)
            data.__setattr__('i', graph_index)
            data_list.append(data)

        data_list = [data_list[i] for i in np.random.permutation(len(data_list)).tolist()]
        return data_list[:idx_valid], data_list[idx_valid:idx_test], data_list[idx_test:]

    train_dataset, valid_dataset, test_dataset = split_dataset(dataset, split)
    return dataset, train_dataset, valid_dataset, test_dataset
