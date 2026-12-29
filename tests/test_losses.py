import unittest

import numpy as np

from tinytorch.nn.loss import BinaryCrossEntropy, MSELoss, SoftmaxCrossEntropy


class SoftmaxCrossEntropyTests(unittest.TestCase):
    def test_loss_and_gradient(self):
        logits = np.array([[2.0, 0.0], [1.0, 3.0], [-1.0, 1.0]])
        labels = np.array([0, 2])
        loss = SoftmaxCrossEntropy()

        value = loss.forward(logits, labels)
        expected_probs = np.exp(logits - logits.max(axis=0, keepdims=True))
        expected_probs /= expected_probs.sum(axis=0, keepdims=True)
        expected_value = -np.mean(np.log(expected_probs[labels, np.arange(2)]))
        expected_gradient = expected_probs.copy()
        expected_gradient[labels, np.arange(2)] -= 1
        expected_gradient /= 2

        self.assertAlmostEqual(value, expected_value)
        np.testing.assert_allclose(loss.backward(), expected_gradient)

    def test_extreme_logits_have_finite_loss(self):
        loss = SoftmaxCrossEntropy()
        value = loss.forward(
            np.array([[1000.0], [-1000.0]]),
            np.array([1]),
        )

        self.assertTrue(np.isfinite(value))
        self.assertEqual(value, 2000.0)
        self.assertTrue(np.isfinite(loss.backward()).all())


class MSELossTests(unittest.TestCase):
    def test_loss_and_gradient(self):
        predictions = np.array([[1.0, 3.0], [2.0, -1.0]])
        targets = np.array([[0.0, 1.0], [2.0, 1.0]])
        loss = MSELoss()

        value = loss.forward(predictions, targets)

        self.assertAlmostEqual(value, np.mean((predictions - targets) ** 2))
        np.testing.assert_allclose(
            loss.backward(),
            2.0 * (predictions - targets) / predictions.size,
        )


class BinaryCrossEntropyTests(unittest.TestCase):
    def test_loss_and_gradient(self):
        logits = np.array([[0.0, 2.0], [-1.0, 1.0]])
        targets = np.array([[0.0, 1.0], [1.0, 0.0]])
        loss = BinaryCrossEntropy()

        value = loss.forward(logits, targets)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        expected_value = np.mean(
            np.maximum(logits, 0)
            - logits * targets
            + np.log1p(np.exp(-np.abs(logits)))
        )

        self.assertAlmostEqual(value, expected_value)
        np.testing.assert_allclose(
            loss.backward(),
            (probabilities - targets) / targets.size,
        )

    def test_extreme_logits_have_finite_loss_and_gradient(self):
        logits = np.array([[-1000.0, 1000.0]])
        targets = np.array([[1.0, 0.0]])
        loss = BinaryCrossEntropy()

        value = loss.forward(logits, targets)

        self.assertTrue(np.isfinite(value))
        self.assertTrue(np.isfinite(loss.backward()).all())


if __name__ == "__main__":
    unittest.main()
