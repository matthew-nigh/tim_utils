import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")


def test_gan_train_generate_save_load(tmp_path):
    from tim_utils.gan import GAN

    torch.manual_seed(0)
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(64, 3)), columns=list("xyz"))
    gan = GAN(features=3, latent_dim=8, device=torch.device("cpu"), scaler_type="standard",
              hidden_dims={"generator": [16], "discriminator": [16]})
    hist = gan.train(data, batch_size=32, epochs=2, save_interval=2, save_dir=str(tmp_path / "ckpt"),
                     verbose=False)
    assert len(hist["g_loss"]) == 2
    assert (tmp_path / "ckpt" / "gan_model_epoch_2_0.pt").exists()
    out = gan.generate(10)
    assert out.shape == (10, 3) and list(out.columns) == list("xyz")

    gan.save(tmp_path / "m.pt")
    gan2 = GAN(features=3, latent_dim=8, device=torch.device("cpu"),
               hidden_dims={"generator": [16], "discriminator": [16]})
    gan2.load(tmp_path / "m.pt")
    assert list(gan2.columns) == list("xyz")


def test_gan_without_scaler_generates():
    from tim_utils.gan import GAN

    data = np.random.default_rng(0).normal(size=(32, 2)).astype(np.float32)
    gan = GAN(features=2, latent_dim=4, device=torch.device("cpu"), mode="wgan",
              hidden_dims={"generator": [8], "discriminator": [8]})
    gan.train(data, batch_size=16, epochs=1, save_interval=None, verbose=False)
    assert gan.generate(5).shape == (5, 2)


def test_alpha_beta_compute_metrics():
    from tim_utils.syn_data import alpha_beta_prec_recall as abpr

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2)).astype(np.float32)
    Y = rng.normal(size=(40, 2)).astype(np.float32)
    old_epochs = abpr.params["epochs"]
    abpr.params["epochs"] = 2
    try:
        res = abpr.compute_metrics(X, Y, steps=5)
    finally:
        abpr.params["epochs"] = old_epochs
    assert len(res["alpha_precision"]) == 5
    assert 0.0 <= res["authenticity"] <= 1.0


def test_new_alpha_beta():
    from tim_utils.syn_data.new_alpha_beta import compute_alpha_beta

    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2)).astype(np.float32)
    Y = rng.normal(size=(30, 2)).astype(np.float32)
    out = compute_alpha_beta(X, Y, np.zeros(2, dtype=np.float32))
    assert len(out) == 6


def test_torch_helpers():
    from tim_utils import utils

    assert utils.torch_device() in {"cpu", "cuda", "mps"}
    assert isinstance(utils.act_func("relu"), torch.nn.ReLU)
