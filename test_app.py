import unittest
import app as a


class Tests(unittest.TestCase):
    def test_causal(self):
        x = a.np.array([[1,2,3,4], [1,2,1,4]])
        p, attn = a.model(a.init(), x)
        a.np.testing.assert_allclose(p[0,:2], p[1,:2])
        self.assertEqual(a.np.triu(attn, 1).sum(), 0)

    def test_gradients(self):
        w = a.init()
        x = a.np.array([[0,0,2,4], [1,2,3,4]])
        loss = lambda: a.model(w, x, x[:,0])
        _, grad = loss()
        for key in w:
            arr = w[key]
            index = a.np.unravel_index(abs(grad[key]).argmax(), arr.shape)
            old = arr[index]
            arr[index] = old + 1e-5
            high = loss()[0]
            arr[index] = old - 1e-5
            low = loss()[0]
            arr[index] = old
            self.assertAlmostEqual((high-low)/2e-5, grad[key][index], places=6)

    def test_copy(self):
        self.assertGreater(a.train()[1], .9)
