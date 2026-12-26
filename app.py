"""A single-head causal Transformer with manual reverse-mode gradients."""
import numpy as np

VOCAB = "abcd?"
WIDTH = 12


def init(seed=4):
    rng = np.random.default_rng(seed)
    return {key: rng.normal(0, .25, shape) for key, shape in {
        "E": (5, WIDTH), "P": (4, WIDTH), "Q": (WIDTH, WIDTH),
        "K": (WIDTH, WIDTH), "V": (WIDTH, WIDTH), "F": (WIDTH, 24),
        "G": (24, WIDTH), "O": (WIDTH, 4)}.items()}


def softmax(z):
    e = np.exp(z-z.max(-1, keepdims=True))
    return e/e.sum(-1, keepdims=True)


def product_grad(x, dy):
    return x.reshape(-1, x.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])


def model(w, ids, targets=None):
    x = w["E"][ids] + w["P"][:ids.shape[1]]
    q, k, v = (x @ w[key] for key in "QKV")
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(WIDTH)
    mask = np.triu(np.ones(scores.shape[1:], bool), 1)
    attn = softmax(np.where(mask, -np.inf, scores))
    h = x + attn @ v
    f = np.tanh(h @ w["F"])
    z = h + f @ w["G"]
    p = softmax(z @ w["O"])
    if targets is None:
        return p, attn
    idx = np.arange(len(ids))
    loss = -np.log(p[idx, -1, targets]).mean()
    d = (p[:, -1] - np.eye(4)[targets]) / len(ids)
    grad = {"O": z[:, -1].T @ d}
    dz = np.zeros_like(z)
    dz[:, -1] = d @ w["O"].T
    grad["G"] = product_grad(f, dz)
    df = (dz @ w["G"].T) * (1-f*f)
    grad["F"] = product_grad(h, df)
    dh = dz + df @ w["F"].T
    da = dh @ v.transpose(0, 2, 1)
    ds = attn * (da-(da*attn).sum(-1, keepdims=True)) / np.sqrt(WIDTH)
    dx = dh.copy()
    for key, delta in zip("QKV", (ds @ k, ds.transpose(0,2,1) @ q,
                                  attn.transpose(0,2,1) @ dh)):
        grad[key] = product_grad(x, delta)
        dx += delta @ w[key].T
    grad["E"] = np.zeros_like(w["E"])
    np.add.at(grad["E"], ids, dx)
    grad["P"] = np.zeros_like(w["P"])
    grad["P"][:ids.shape[1]] = dx.sum(0)
    return loss, grad


def train():
    w = init()
    data = np.array([[i,j,k,4] for i in range(4) for j in range(4) for k in range(4)])
    train_ids = data[data[:,1] != data[:,2]]
    test = data[data[:,1] == data[:,2]]
    for _ in range(240):
        loss, gradients = model(w, train_ids, train_ids[:,0])
        for key in w:
            w[key] -= .25 * gradients[key]
    pred, attention = model(w, test)
    return loss, (pred[:, -1].argmax(1)==test[:,0]).mean(), attention[0]


if __name__ == "__main__":
    loss, acc, weights = train()
    print("Copy first token | training loss", loss, "| held-out accuracy", acc)
    print("Attention by position\n", weights.round(3))
