"""Comprehensive tests for tinytorch.

Run from the project root:   python -m pytest -q
Gradient checks use float64 and tiny networks (two forward passes per parameter entry).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `import tinytorch` works

import tinytorch.nn as nn
import tinytorch.optim as optim
from tinytorch.nn.module import Module, Parameter


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


# ----------------------------------------------------------------------------- helpers

def numeric_grad(f, arr, eps=1e-6):
    """Centered finite differences of the scalar function f() w.r.t. arr (perturbed in place)."""
    g = np.zeros_like(arr)
    for i in np.ndindex(*arr.shape):
        old = arr[i]
        arr[i] = old + eps
        fp = float(f())
        arr[i] = old - eps
        fm = float(f())
        arr[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def run_backward(model, loss_fn, X, Y):
    """Forward + backward for either loss style (attached model or standalone).
    Returns dX when the loss is standalone, else None."""
    model.zero_grad()
    loss_fn(model(X), Y)
    dZ = loss_fn.backward()
    return model.backward(dZ) if dZ is not None else None


ACTS = {
    "relu": lambda: nn.ReLU(),
    "leaky": lambda: nn.LeakyReLU(0.1),
    "elu": lambda: nn.ELU(1.0),
    "elu_half": lambda: nn.ELU(0.5),
}


def make_targets(loss_name, C, N):
    if loss_name == "softmax":
        return np.random.randint(0, C, N)
    if loss_name == "mse":
        return np.random.randn(C, N)
    return np.random.randint(0, 2, (C, N)).astype(float)       # bce


def make_loss(loss_name, model=None):
    cls = {"softmax": nn.SoftmaxCrossEntropy, "mse": nn.MSELoss, "bce": nn.BinaryCrossEntropy}[loss_name]
    return cls(model) if model is not None else cls()


# ----------------------------------------------------------------------------- Parameter / Module

class TestModule:
    def test_parameter_grad_is_zero_buffer_of_same_shape(self):
        p = Parameter(np.random.randn(3, 4))
        assert p.grad.shape == p.data.shape
        assert not p.grad.any()

    def test_base_forward_backward_not_implemented(self):
        m = Module()
        with pytest.raises(NotImplementedError):
            m.forward(1)
        with pytest.raises(NotImplementedError):
            m.backward(1)

    def test_setattr_registers_parameters_and_modules_only(self):
        class Dummy(Module):
            def __init__(self):
                super().__init__()
                self.w = Parameter(np.ones(3))
                self.child = nn.ReLU()
                self.plain = np.zeros(2)
                self.layers = [nn.ReLU()]            # lists are not registered

        d = Dummy()
        assert [k for k, _ in d.named_parameters()] == ["w"]
        assert list(d._modules) == ["child"]
        assert d.plain.shape == (2,)

    def test_call_dispatches_to_forward(self):
        layer = nn.Linear(3, 2)
        X = np.random.randn(3, 4)
        assert np.array_equal(layer(X), layer.forward(X))

    def test_named_parameters_flat(self):
        model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3))
        assert [k for k, _ in model.named_parameters()] == ["0.W", "0.b", "2.W", "2.b"]
        assert all(isinstance(p, Parameter) for p in model.parameters())
        assert len(list(model.parameters())) == 4

    def test_named_parameters_nested(self):
        inner = nn.Sequential(nn.Linear(4, 5), nn.ReLU())
        model = nn.Sequential(inner, nn.Linear(5, 3))
        assert [k for k, _ in model.named_parameters()] == ["0.0.W", "0.0.b", "1.W", "1.b"]

    def test_parameters_generator_is_single_use(self):
        model = nn.Sequential(nn.Linear(2, 2))
        gen = model.parameters()
        assert len(list(gen)) == 2
        assert len(list(gen)) == 0                    # exhausted
        assert len(list(model.parameters())) == 2     # a fresh call works

    def test_zero_grad_is_in_place(self):
        model = nn.Sequential(nn.Linear(3, 3), nn.ReLU(), nn.Linear(3, 2))
        for p in model.parameters():
            p.grad += 5.0
        ids = [id(p.grad) for p in model.parameters()]
        model.zero_grad()
        assert all(not p.grad.any() for p in model.parameters())
        assert ids == [id(p.grad) for p in model.parameters()]

    def test_state_dict_is_a_snapshot(self):
        model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
        sd = model.state_dict()
        orig = {k: v.copy() for k, v in sd.items()}
        assert set(sd) == {"0.W", "0.b", "2.W", "2.b"}
        for p in model.parameters():                  # keep training...
            p.data += 1.0
        for k in sd:                                  # ...the snapshot must not move
            assert np.array_equal(sd[k], orig[k])

    def test_load_state_dict_restores_values_in_place(self):
        model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
        X = np.random.randn(3, 5)
        out_before = model(X)
        sd = model.state_dict()
        ids = [id(p.data) for p in model.parameters()]
        for p in model.parameters():
            p.data += 1.0
        assert not np.allclose(model(X), out_before)
        model.load_state_dict(sd)
        assert ids == [id(p.data) for p in model.parameters()]    # same buffers
        assert np.allclose(model(X), out_before)

    def test_train_eval_propagate_to_children(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Sequential(nn.Linear(2, 2)))
        model.eval()
        assert model.training is False
        assert all(m.training is False for m in model.layers)
        assert model.layers[2].layers[0].training is False
        model.train()
        assert model.training and all(m.training for m in model.layers)


# ----------------------------------------------------------------------------- Linear

class TestLinear:
    def test_shapes_and_bias_init(self):
        layer = nn.Linear(5, 7)
        assert layer.W.data.shape == (7, 5)
        assert layer.b.data.shape == (7, 1)
        assert not layer.b.data.any()
        assert layer(np.random.randn(5, 11)).shape == (7, 11)

    def test_he_initialization_scale(self):
        fan_in, fan_out = 200, 300
        layer = nn.Linear(fan_in, fan_out)
        assert layer.W.data.std() == pytest.approx(np.sqrt(2.0 / fan_in), rel=0.05)
        assert abs(layer.W.data.mean()) < 0.01

    def test_forward_matches_manual_and_does_not_mutate_input(self):
        layer = nn.Linear(3, 2)
        layer.b.data[...] = np.array([[1.0], [-2.0]])
        X = np.random.randn(3, 6)
        X_copy = X.copy()
        out = layer(X)
        assert np.allclose(out, layer.W.data @ X + layer.b.data)
        assert np.array_equal(X, X_copy)

    def test_backward_matches_formulas(self):
        layer = nn.Linear(4, 3)
        X = np.random.randn(4, 9)
        layer(X)
        dZ = np.random.randn(3, 9)
        dX = layer.backward(dZ)
        assert np.allclose(layer.W.grad, dZ @ X.T)
        assert np.allclose(layer.b.grad, dZ.sum(axis=1, keepdims=True))
        assert np.allclose(dX, layer.W.data.T @ dZ)
        assert layer.W.grad.shape == layer.W.data.shape
        assert layer.b.grad.shape == layer.b.data.shape
        assert dX.shape == X.shape

    def test_gradients_accumulate_until_zeroed(self):
        layer = nn.Linear(3, 2)
        X, dZ = np.random.randn(3, 5), np.random.randn(2, 5)
        layer(X); layer.backward(dZ)
        g1 = layer.W.grad.copy()
        layer(X); layer.backward(dZ)
        assert np.allclose(layer.W.grad, 2 * g1)
        layer.zero_grad()
        assert not layer.W.grad.any() and not layer.b.grad.any()

    def test_single_sample_column_vector(self):
        layer = nn.Linear(3, 2)
        x = np.random.randn(3, 1)
        out = layer(x)
        assert out.shape == (2, 1)
        assert layer.backward(np.ones((2, 1))).shape == (3, 1)


# ----------------------------------------------------------------------------- Activations

class TestActivations:
    def test_relu_values(self):
        X = np.array([[-1.0, 0.0, 2.0]])
        assert np.array_equal(nn.ReLU()(X), [[0.0, 0.0, 2.0]])

    def test_leaky_relu_values(self):
        X = np.array([[-1.0, 0.0, 2.0]])
        assert np.allclose(nn.LeakyReLU(0.1)(X), [[-0.1, 0.0, 2.0]])

    def test_elu_values(self):
        X = np.array([[-1.0, 0.0, 2.0]])
        assert np.allclose(nn.ELU(1.0)(X), [[np.exp(-1) - 1, 0.0, 2.0]])
        assert np.allclose(nn.ELU(0.5)(X), [[0.5 * (np.exp(-1) - 1), 0.0, 2.0]])

    def test_elu_no_overflow_for_large_inputs(self):
        X = np.array([[1000.0, -1000.0, 0.5]])
        with np.errstate(over="raise", invalid="raise"):
            out = nn.ELU(1.0)(X)
        assert np.allclose(out, [[1000.0, -1.0, 0.5]])

    @pytest.mark.parametrize("name", ACTS)
    def test_does_not_mutate_input(self, name):
        X = np.random.randn(4, 6)
        X_copy = X.copy()
        ACTS[name]()(X)
        assert np.array_equal(X, X_copy)

    @pytest.mark.parametrize("name", ACTS)
    def test_shape_preserved(self, name):
        X = np.random.randn(4, 6)
        act = ACTS[name]()
        assert act(X).shape == X.shape
        assert act.backward(np.ones_like(X)).shape == X.shape

    @pytest.mark.parametrize("name", ACTS)
    def test_has_no_parameters(self, name):
        assert list(ACTS[name]().parameters()) == []

    @pytest.mark.parametrize("name", ACTS)
    def test_backward_matches_finite_differences(self, name):
        act = ACTS[name]()
        X = np.random.randn(4, 6)                    # random floats essentially never hit the kink at 0
        G = np.random.randn(4, 6)                    # non-trivial upstream gradient
        act(X)
        analytic = act.backward(G)                   # before the perturbed forwards overwrite the cache
        numeric = numeric_grad(lambda: np.sum(act(X) * G), X)
        assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-7)

    def test_leaky_and_elu_have_nonzero_gradient_for_negative_inputs(self):
        X = -np.ones((2, 2))
        G = np.ones((2, 2))
        for act in (nn.LeakyReLU(0.1), nn.ELU(1.0)):
            act(X)
            assert (act.backward(G) > 0).all()
        nn.ReLU()(X)
        relu = nn.ReLU(); relu(X)
        assert not relu.backward(G).any()


# ----------------------------------------------------------------------------- Losses

class TestSoftmaxCrossEntropy:
    def test_uniform_logits_give_log_c(self):
        C, N = 10, 8
        loss = nn.SoftmaxCrossEntropy()(np.zeros((C, N)), np.random.randint(0, C, N))
        assert loss == pytest.approx(np.log(C))

    def test_matches_naive_implementation(self):
        Z = np.random.randn(5, 12)
        Y = np.random.randint(0, 5, 12)
        P = np.exp(Z) / np.exp(Z).sum(axis=0)
        naive = -np.mean(np.log(P[Y, np.arange(12)]))
        assert nn.SoftmaxCrossEntropy()(Z, Y) == pytest.approx(naive)

    def test_huge_logits_are_stable(self):
        with np.errstate(over="raise", invalid="raise"):
            loss = nn.SoftmaxCrossEntropy()(np.full((10, 4), 1000.0), np.zeros(4, dtype=int))
        assert loss == pytest.approx(np.log(10))

    def test_confident_correct_prediction_has_near_zero_loss(self):
        Z = np.zeros((3, 2)); Z[0, 0] = 50; Z[2, 1] = 50
        assert nn.SoftmaxCrossEntropy()(Z, np.array([0, 2])) < 1e-12

    def test_shift_invariance(self):
        Z, Y = np.random.randn(4, 6), np.random.randint(0, 4, 6)
        loss = nn.SoftmaxCrossEntropy()
        assert loss(Z, Y) == pytest.approx(loss(Z + 123.0, Y))

    def test_backward_is_p_minus_onehot_over_n(self):
        C, N = 4, 7
        Z, Y = np.random.randn(C, N), np.random.randint(0, C, N)
        loss = nn.SoftmaxCrossEntropy()
        loss(Z, Y)
        dZ = loss.backward()
        onehot = np.zeros((C, N)); onehot[Y, np.arange(N)] = 1
        P = np.exp(Z) / np.exp(Z).sum(axis=0)
        assert np.allclose(dZ, (P - onehot) / N)
        assert np.allclose(dZ.sum(axis=0), 0)        # softmax is shift-invariant

    def test_backward_does_not_corrupt_cache(self):
        loss = nn.SoftmaxCrossEntropy()
        loss(np.random.randn(3, 5), np.random.randint(0, 3, 5))
        assert np.array_equal(loss.backward(), loss.backward())

    def test_predict_is_argmax_over_classes(self):
        Z = np.array([[0.1, 5.0], [2.0, 0.0], [1.0, 1.0]])
        assert np.array_equal(nn.SoftmaxCrossEntropy.predict(Z), [1, 0])


class TestMSELoss:
    def test_zero_for_identical(self):
        A = np.random.randn(2, 5)
        assert nn.MSELoss()(A, A.copy()) == 0.0

    def test_value_and_gradient(self):
        Z, Y = np.random.randn(2, 5), np.random.randn(2, 5)
        loss = nn.MSELoss()
        assert loss(Z, Y) == pytest.approx(np.mean((Z - Y) ** 2))
        assert np.allclose(loss.backward(), 2 * (Z - Y) / Z.size)


class TestBinaryCrossEntropy:
    def test_zero_logits_give_ln2(self):
        assert nn.BinaryCrossEntropy()(np.zeros((1, 5)), np.ones((1, 5))) == pytest.approx(np.log(2))

    def test_matches_naive_implementation(self):
        Z = np.random.randn(2, 9)
        Y = np.random.randint(0, 2, (2, 9)).astype(float)
        s = 1 / (1 + np.exp(-Z))
        naive = -np.mean(Y * np.log(s) + (1 - Y) * np.log(1 - s))
        assert nn.BinaryCrossEntropy()(Z, Y) == pytest.approx(naive)

    def test_extreme_logits_are_stable(self):
        bce = nn.BinaryCrossEntropy()
        with np.errstate(over="raise", invalid="raise"):
            assert bce(np.array([[1000.0]]), np.array([[1.0]])) == pytest.approx(0.0, abs=1e-12)
            assert bce(np.array([[-1000.0]]), np.array([[0.0]])) == pytest.approx(0.0, abs=1e-12)
            assert bce(np.array([[1000.0, -1000.0]]), np.array([[0.0, 1.0]])) == pytest.approx(1000.0)

    def test_backward_is_sigmoid_minus_y_over_size(self):
        Z = np.random.randn(2, 6)
        Y = np.random.randint(0, 2, (2, 6)).astype(float)
        bce = nn.BinaryCrossEntropy()
        bce(Z, Y)
        assert np.allclose(bce.backward(), (1 / (1 + np.exp(-Z)) - Y) / Z.size)

    def test_predict_thresholds_at_zero_logit(self):
        Z = np.array([[-2.0, 0.5, 3.0]])
        assert np.array_equal(nn.BinaryCrossEntropy.predict(Z), [[0, 1, 1]])


# ----------------------------------------------------------------------------- Sequential

class TestSequential:
    def test_forward_chains_layers_in_order(self):
        l1, act, l2 = nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3)
        model = nn.Sequential(l1, act, l2)
        X = np.random.randn(4, 7)
        assert np.allclose(model(X), l2(act(l1(X))))

    def test_len_and_indexing(self):
        l1, act = nn.Linear(2, 2), nn.ReLU()
        model = nn.Sequential(l1, act)
        assert len(model) == 2
        assert model[0] is l1 and model[1] is act

    def test_backward_returns_input_gradient_shape(self):
        model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3))
        X = np.random.randn(4, 7)
        out = model(X)
        assert model.backward(np.ones_like(out)).shape == X.shape

    def test_backward_visits_every_layer(self):
        model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3))
        model.zero_grad()
        out = model(np.random.randn(4, 7))
        model.backward(np.random.randn(*out.shape))
        assert all(p.grad.any() for p in model.parameters())


# ----------------------------------------------------------------------------- End-to-end gradient checks

class TestGradientCheck:
    @pytest.mark.parametrize("loss_name", ["softmax", "mse", "bce"])
    @pytest.mark.parametrize("act_name", list(ACTS))
    def test_parameter_gradients(self, act_name, loss_name):
        C, N = 3, 8
        model = nn.Sequential(nn.Linear(5, 6), ACTS[act_name](), nn.Linear(6, C))
        loss_fn = make_loss(loss_name)
        X, Y = np.random.randn(5, N), make_targets(loss_name, C, N)

        run_backward(model, loss_fn, X, Y)           # analytic first: perturbed forwards overwrite caches
        for name, p in model.named_parameters():
            numeric = numeric_grad(lambda: loss_fn(model(X), Y), p.data)
            assert np.allclose(p.grad, numeric, rtol=1e-5, atol=1e-7), name

    @pytest.mark.parametrize("loss_name", ["softmax", "mse", "bce"])
    def test_input_gradient(self, loss_name):
        C, N = 3, 6
        model = nn.Sequential(nn.Linear(4, 5), nn.ELU(), nn.Linear(5, C))
        loss_fn = make_loss(loss_name)
        X, Y = np.random.randn(4, N), make_targets(loss_name, C, N)

        dX = run_backward(model, loss_fn, X, Y)
        numeric = numeric_grad(lambda: loss_fn(model(X), Y), X)
        assert np.allclose(dX, numeric, rtol=1e-5, atol=1e-7)

    def test_deeper_network(self):
        model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 5), nn.LeakyReLU(0.05),
                              nn.Linear(5, 3))
        loss_fn = nn.SoftmaxCrossEntropy()
        X, Y = np.random.randn(4, 7), np.random.randint(0, 3, 7)
        run_backward(model, loss_fn, X, Y)
        for name, p in model.named_parameters():
            numeric = numeric_grad(lambda: loss_fn(model(X), Y), p.data)
            assert np.allclose(p.grad, numeric, rtol=1e-5, atol=1e-7), name

    def test_gradients_accumulate_across_batches(self):
        model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3))
        loss_fn = nn.SoftmaxCrossEntropy()
        X, Y = np.random.randn(4, 6), np.random.randint(0, 3, 6)
        run_backward(model, loss_fn, X, Y)
        g1 = {k: p.grad.copy() for k, p in model.named_parameters()}
        loss_fn(model(X), Y)                         # second backward WITHOUT zero_grad
        model.backward(loss_fn.backward())
        for k, p in model.named_parameters():
            assert np.allclose(p.grad, 2 * g1[k])

    def test_attached_loss_matches_standalone(self):
        X, Y = np.random.randn(4, 6), np.random.randint(0, 3, 6)

        def grads(attached):
            np.random.seed(1)
            model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3))
            loss_fn = nn.SoftmaxCrossEntropy(model) if attached else nn.SoftmaxCrossEntropy()
            run_backward(model, loss_fn, X, Y)
            return {k: p.grad.copy() for k, p in model.named_parameters()}

        a, s = grads(True), grads(False)
        assert a.keys() == s.keys()
        for k in a:
            assert np.allclose(a[k], s[k])


# ----------------------------------------------------------------------------- Optimizer

class TestSGD:
    def test_plain_step(self):
        p = Parameter(np.array([1.0, -2.0]))
        p.grad[...] = [0.5, 1.0]
        optim.SGD([p], lr=0.1).step()
        assert np.allclose(p.data, [0.95, -2.1])

    def test_momentum_two_steps(self):
        p = Parameter(np.array([1.0]))
        opt = optim.SGD([p], lr=0.1, momentum=0.9)
        p.grad[...] = [1.0]
        opt.step()                                   # v = 1.0        -> p = 0.9
        assert np.allclose(p.data, [0.9])
        opt.step()                                   # v = 0.9*1 + 1  -> p = 0.9 - 0.19
        assert np.allclose(p.data, [0.71])

    def test_updates_in_place(self):
        p = Parameter(np.ones(3))
        buf = p.data
        p.grad[...] = 1.0
        optim.SGD([p], lr=0.5, momentum=0.9).step()
        assert p.data is buf

    def test_accepts_single_use_generator(self):
        model = nn.Sequential(nn.Linear(2, 2))
        opt = optim.SGD(model.parameters(), lr=0.1)  # a generator, consumed by the constructor
        before = [p.data.copy() for p in model.parameters()]
        for p in model.parameters():
            p.grad[...] = 1.0
        opt.step()
        opt.step()                                   # second step must still update
        for b, p in zip(before, model.parameters()):
            assert np.allclose(p.data, b - 0.2)

    def test_zero_grad_resets_gradients(self):
        p = Parameter(np.ones(2))
        opt = optim.SGD([p], lr=0.1)
        p.grad[...] = 3.0
        opt.zero_grad()
        assert not p.grad.any()

    def test_zero_lr_changes_nothing(self):
        p = Parameter(np.ones(2))
        p.grad[...] = 1.0
        optim.SGD([p], lr=0.0, momentum=0.9).step()
        assert np.array_equal(p.data, np.ones(2))

    @pytest.mark.parametrize("momentum", [0.0, 0.9])
    def test_minimizes_quadratic(self, momentum):
        p = Parameter(np.array([5.0, -3.0]))
        opt = optim.SGD([p], lr=0.05, momentum=momentum)
        for _ in range(300):
            p.grad[...] = 2 * p.data                 # gradient of ||p||^2
            opt.step()
        assert np.allclose(p.data, 0, atol=1e-3)


# ----------------------------------------------------------------------------- Integration

def make_blobs(n_per_class=20, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]])
    X = np.concatenate([c + 0.5 * rng.standard_normal((n_per_class, 2)) for c in centers]).T
    Y = np.repeat(np.arange(3), n_per_class)
    return X, Y


def train_blobs(steps=200, seed=0):
    np.random.seed(seed)
    X, Y = make_blobs()
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 3))
    loss_fn = nn.SoftmaxCrossEntropy()
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        losses.append(float(loss_fn(model(X), Y)))
        model.backward(loss_fn.backward())
        opt.step()
    return model, loss_fn, X, Y, losses


class TestTraining:
    def test_learns_separable_blobs(self):
        model, loss_fn, X, Y, losses = train_blobs()
        assert losses[-1] < 0.2 * losses[0]
        assert np.mean(nn.SoftmaxCrossEntropy.predict(model(X)) == Y) >= 0.95

    def test_runs_are_reproducible_with_same_seed(self):
        m1 = train_blobs(steps=50, seed=3)[0]
        m2 = train_blobs(steps=50, seed=3)[0]
        for (k1, p1), (k2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            assert k1 == k2 and np.array_equal(p1.data, p2.data)

    def test_minibatch_training_also_converges(self):
        np.random.seed(0)
        X, Y = make_blobs()
        model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 3))
        loss_fn = nn.SoftmaxCrossEntropy()
        opt = optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        rng = np.random.default_rng(42)
        for _ in range(60):
            idx = rng.permutation(X.shape[1])
            for s in range(0, len(idx), 16):
                b = idx[s:s + 16]
                opt.zero_grad()
                loss_fn(model(X[:, b]), Y[b])
                model.backward(loss_fn.backward())
                opt.step()
        assert np.mean(nn.SoftmaxCrossEntropy.predict(model(X)) == Y) >= 0.95

    def test_best_weights_snapshot_and_restore(self):
        model, loss_fn, X, Y, _ = train_blobs(steps=100)
        best = model.state_dict()
        best_loss = float(loss_fn(model(X), Y))
        opt = optim.SGD(model.parameters(), lr=5.0)  # absurd lr: wreck the weights
        for _ in range(5):
            opt.zero_grad()
            loss_fn(model(X), Y)
            model.backward(loss_fn.backward())
            opt.step()
        model.load_state_dict(best)
        assert float(loss_fn(model(X), Y)) == pytest.approx(best_loss)
