"""INT8 post-training quantisation: model sizes, layers and outputs."""
import pytest
import torch

from models.conv_ae import ConvAE
from models.vae import VAE
from models.vanilla_ae import VanillaAE

pytest.importorskip("psutil")
from quantisation.ptq import apply_dynamic_quantisation, get_model_size_mb  # noqa: E402

# FP32 and INT8 size in MB, Table III of the paper
TABLE_III = [
    pytest.param(VanillaAE, 48.07, 12.07, id="VanillaAE"),
    pytest.param(lambda: ConvAE(bottleneck=32), 5.71, 2.76, id="ConvAE-d32"),
    pytest.param(VAE, 8.30, 3.87, id="VAE"),
]


@pytest.mark.parametrize("build, fp32_mb, int8_mb", TABLE_III)
def test_sizes_match_table_iii(build, fp32_mb, int8_mb, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the size is measured on a temporary file
    model = build()
    assert get_model_size_mb(model) == pytest.approx(fp32_mb, rel=0.01)
    assert get_model_size_mb(apply_dynamic_quantisation(model)) == pytest.approx(int8_mb, rel=0.01)


@pytest.mark.parametrize("build", [VanillaAE, ConvAE, VAE])
def test_only_linear_layers_are_quantised(build):
    quantised = apply_dynamic_quantisation(build())
    assert not any(type(m) is torch.nn.Linear for m in quantised.modules())
    convolutions = [m for m in quantised.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.ConvTranspose1d))]
    assert all(m.weight.dtype == torch.float32 for m in convolutions)


@pytest.mark.parametrize("build", [VanillaAE, ConvAE, VAE])
def test_int8_output_stays_close_to_fp32(build):
    torch.manual_seed(0)
    model = build().eval()
    quantised = apply_dynamic_quantisation(model)
    x = torch.randn(4, 12, 1000)
    with torch.no_grad():
        torch.manual_seed(1)
        expected = model(x).x_hat
        torch.manual_seed(1)
        actual = quantised(x).x_hat
    assert (actual - expected).abs().max() < 0.05 * expected.abs().max()
