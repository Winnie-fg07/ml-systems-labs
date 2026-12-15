import numpy as np
import pytest
import torch

from preprocess import MEAN, STD, InputError, features, input_hash, normalize, to_batch, to_tensor, validate_image


def good():
    return np.random.default_rng(0).random((28, 28)).tolist()


def test_valid_image_passes():
    arr = validate_image(good())
    assert arr.shape == (28, 28) and arr.dtype == np.float32


def test_edges_0_and_1_are_valid():
    validate_image([[0.0] * 28] * 27 + [[1.0] * 28])


@pytest.mark.parametrize("bad", [
    [[0.5] * 28] * 27,                 # 27 rows
    [[0.5] * 27] * 28,                 # 27 columns
    [0.5] * 784,                       # flat
    [[[0.5] * 28] * 28],               # extra dimension
    [[0.5] * 28] * 27 + [[0.5] * 5],   # ragged
])
def test_wrong_shape_rejected(bad):
    with pytest.raises(InputError):
        validate_image(bad)


@pytest.mark.parametrize("value", [-0.01, 1.01, 255.0])
def test_out_of_range_rejected(value):
    img = good()
    img[3][4] = value
    with pytest.raises(InputError, match=r"\[0, 1\]"):
        validate_image(img)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nan_inf_rejected(value):
    img = good()
    img[0][0] = value
    with pytest.raises(InputError):
        validate_image(img)


def test_not_a_list_rejected():
    with pytest.raises(InputError):
        validate_image("hello")


def test_normalize_matches_training():
    x = np.array([[0.0, MEAN, 1.0]], dtype=np.float32)
    out = normalize(x)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[-MEAN / STD, 0.0, (1 - MEAN) / STD]], rtol=1e-6)


def test_tensor_shapes():
    arr = validate_image(good())
    t = to_tensor(arr)
    assert t.shape == (1, 1, 28, 28) and t.dtype == torch.float32
    assert to_batch(np.stack([arr, arr, arr])).shape == (3, 1, 28, 28)


def test_hash_and_features():
    a = validate_image(good())
    assert input_hash(a) == input_hash(a.copy())
    b = a.copy()
    b[0, 0] = 1 - b[0, 0]
    assert input_hash(a) != input_hash(b)
    f = features(a)
    assert abs(f["input_mean"] - a.mean()) < 1e-4 and abs(f["input_std"] - a.std()) < 1e-4