"""Client partitioning and federated averaging."""
import numpy as np
import pytest
import torch

from models.conv_ae import ConvAE
from scripts.partition_clients import dirichlet_partition
from scripts.run_federated import fedavg_aggregate, local_train, partition_iid
from utils.dataset import create_dataloaders, create_synthetic_data
from utils.reproducibility import set_seed


class TestFedAvg:
    def test_clients_are_weighted_by_size(self):
        small = [np.array([4.0, 8.0]), np.array([[5.0]])]
        large = [np.array([0.0, 0.0]), np.array([[1.0]])]
        merged = fedavg_aggregate([large, small], [300, 100])
        np.testing.assert_allclose(merged[0], [1.0, 2.0])
        np.testing.assert_allclose(merged[1], [[2.0]])

    def test_identical_clients_change_nothing(self):
        params = ConvAE(bottleneck=8).get_parameters()
        merged = fedavg_aggregate([params, params, params], [5, 50, 500])
        for before, after in zip(params, merged):
            np.testing.assert_allclose(after, before, rtol=1e-5)

    def test_one_round_returns_a_usable_model(self):
        set_seed(42)
        splits = create_synthetic_data(n_train=64, n_val=16, n_test=16)
        start = ConvAE(bottleneck=8).get_parameters()
        updates, sizes = [], []
        for client in partition_iid(splits, 2, seed=42):
            model = ConvAE(bottleneck=8)
            model.set_parameters(start)
            params, n, loss = local_train(model, create_dataloaders(client, batch_size=8), 1, "conv")
            updates.append(params)
            sizes.append(n)
            assert np.isfinite(loss)

        merged = ConvAE(bottleneck=8)
        merged.set_parameters(fedavg_aggregate(updates, sizes))
        assert any(not np.allclose(a, b) for a, b in zip(start, merged.get_parameters()))
        merged.eval()
        with torch.no_grad():
            out = merged(splits["test"].signals[:4]).x_hat
        assert out.shape == (4, 12, 1000)
        assert torch.isfinite(out).all()


class TestPartitioning:
    def test_iid_uses_every_recording_once(self):
        splits = create_synthetic_data(n_train=103, n_val=20, n_test=20)
        clients = partition_iid(splits, 10, seed=42)
        assert [len(c["train"]) for c in clients] == [10] * 9 + [13]
        pooled = torch.cat([c["train"].signals for c in clients])[:, 0, 0]
        assert torch.equal(pooled.sort().values, splits["train"].signals[:, 0, 0].sort().values)

    def test_dirichlet_uses_every_recording_once(self):
        parts = dirichlet_partition(np.zeros(500, dtype=int), num_clients=10, alpha=0.5, seed=42)
        assert len(parts) == 10
        assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(500))

    def test_dirichlet_is_repeatable(self):
        labels = np.zeros(500, dtype=int)
        first, second = (dirichlet_partition(labels, 10, 0.5, seed=7) for _ in range(2))
        assert all(np.array_equal(a, b) for a, b in zip(first, second))

    def test_smaller_alpha_gives_more_unequal_clients(self):
        labels = np.zeros(2000, dtype=int)

        def spread(alpha):
            return np.mean([np.std([len(p) for p in dirichlet_partition(labels, 10, alpha, seed=s)])
                            for s in range(10)])

        assert spread(0.1) > spread(0.5) > spread(10.0)
