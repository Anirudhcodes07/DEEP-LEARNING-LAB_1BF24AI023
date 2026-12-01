import argparse
import concurrent.futures
import io
import os
import re
import urllib.request
import wave
import zipfile

import numpy as np
import matplotlib.pyplot as plt

try:
    OUT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    OUT_DIR = os.getcwd()

FSDD_ZIP = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"
FSDD_RAW = "https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings/"
FSDD_SPEAKERS = ["george", "jackson", "lucas", "nicolas", "theo", "yweweler"]
SAMPLE_RATE = 8000
MAX_FRAMES = 50


def out_path(name):
    return os.path.join(OUT_DIR, name)


def show_and_save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()
    plt.close("all")


def download_fsdd(rec_dir):
    os.makedirs(rec_dir, exist_ok=True)
    if len([f for f in os.listdir(rec_dir) if f.endswith(".wav")]) >= 3000:
        return
    print("Downloading Free Spoken Digit Dataset (about 15 MB, first run only)...")
    try:
        with urllib.request.urlopen(FSDD_ZIP, timeout=60) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                if "/recordings/" in name and name.endswith(".wav"):
                    with open(os.path.join(rec_dir, os.path.basename(name)), "wb") as f:
                        f.write(z.read(name))
        return
    except Exception as exc:
        print(f"Zip download failed ({exc}); downloading files one by one...")

    names = [f"{d}_{s}_{i}.wav" for d in range(10) for s in FSDD_SPEAKERS for i in range(50)]

    def fetch(name):
        path = os.path.join(rec_dir, name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(FSDD_RAW + name, path)

    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        list(ex.map(fetch, names))


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr, n, width, ch = w.getframerate(), w.getnframes(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if width == 1:
        x = x - 128.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    x = x / (np.abs(x).max() + 1e-9)
    if sr != SAMPLE_RATE:
        t_new = np.arange(0, len(x) / sr, 1.0 / SAMPLE_RATE)
        x = np.interp(t_new, np.arange(len(x)) / sr, x)
    return x


def mel_filterbank(n_filters, n_fft, sr):
    hz_to_mel = lambda f: 2595 * np.log10(1 + f / 700.0)
    mel_to_hz = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    mels = np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_filters + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(mels) / sr).astype(int)
    fb = np.zeros((n_filters, n_fft // 2 + 1))
    for m in range(1, n_filters + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb


def mfcc(signal, sr=SAMPLE_RATE, n_mfcc=13, n_filters=26, frame_ms=25, hop_ms=10, n_fft=256):
    signal = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])
    flen, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(signal) < flen:
        signal = np.pad(signal, (0, flen - len(signal)))
    n_frames = 1 + (len(signal) - flen) // hop
    idx = np.arange(flen)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = signal[idx] * np.hamming(flen)
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2 / n_fft
    energy = power.sum(1)
    log_mel = np.log(power @ mel_filterbank(n_filters, n_fft, sr).T + 1e-10)
    k = np.arange(n_filters)
    dct = np.cos(np.pi / n_filters * (k[None, :] + 0.5) * np.arange(n_mfcc)[:, None])
    feats = log_mel @ dct.T

    keep = np.where(energy > 0.05 * energy.max())[0]
    if len(keep):
        feats = feats[keep[0]: keep[-1] + 1]
    if len(feats) > MAX_FRAMES:
        feats = feats[np.linspace(0, len(feats) - 1, MAX_FRAMES).astype(int)]
    return feats


def prepare_fsdd_mfcc(cache_file):
    if os.path.exists(cache_file):
        return
    rec_dir = out_path(os.path.join("fsdd_recordings"))
    download_fsdd(rec_dir)
    print("Computing MFCC sequences...")
    X_tr, y_tr, X_te, y_te = [], [], [], []
    for name in sorted(os.listdir(rec_dir)):
        m = re.match(r"(\d)_(\w+)_(\d+)\.wav$", name)
        if not m:
            continue
        digit, idx = int(m.group(1)), int(m.group(3))
        feats = mfcc(read_wav(os.path.join(rec_dir, name)))
        if idx < 5:
            X_te.append(feats); y_te.append(digit)
        else:
            X_tr.append(feats); y_tr.append(digit)
    obj = lambda L: np.array(L + [None], dtype=object)[:-1]
    np.savez(cache_file, X=obj(X_tr), y=np.array(y_tr), X_test=obj(X_te), y_test=np.array(y_te))
    print(f"Saved {cache_file}")


def make_synthetic_mfcc(n_per_class=60, n_mfcc=13, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    base = rng.normal(0, 1, (10, n_mfcc))
    freq = rng.uniform(0.05, 0.4, (10, n_mfcc))
    for d in range(10):
        for _ in range(n_per_class):
            T = rng.integers(25, 45)
            t = np.arange(T)[:, None]
            seq = base[d] * np.sin(freq[d] * t + rng.uniform(0, 0.5)) + 0.4 * rng.normal(size=(T, n_mfcc))
            X.append(seq)
            y.append(d)
    return X, np.array(y)


def load_mfcc(path):
    d = np.load(path, allow_pickle=True)
    X, y = list(d["X"]), np.asarray(d["y"]).astype(int)
    if "X_test" in d.files:
        return X, y, list(d["X_test"]), np.asarray(d["y_test"]).astype(int)
    return X, y, None, None


def stratified_split(X, y, test_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        k = int(len(idx) * test_frac)
        te += list(idx[:k])
        tr += list(idx[k:])
    return [X[i] for i in tr], y[tr], [X[i] for i in te], y[te]


def standardize(train, *others):
    frames = np.concatenate(train, axis=0)
    mu, sd = frames.mean(0), frames.std(0) + 1e-8
    f = lambda S: [(np.asarray(s, dtype=np.float64) - mu) / sd for s in S]
    return (f(train),) + tuple(f(o) for o in others)


class VanillaRNN:
    """h_t = tanh(x_t Wxh + h_(t-1) Whh + bh),  y = softmax(h_T Why + by)"""

    def __init__(self, n_in, n_hid, n_out, seed=0, dtype=np.float64):
        rng = np.random.default_rng(seed)
        self.H = n_hid
        self.params = {
            "Wxh": rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hid)),
            "Whh": np.linalg.qr(rng.normal(size=(n_hid, n_hid)))[0],
            "bh": np.zeros(n_hid),
            "Why": rng.normal(0, 1 / np.sqrt(n_hid), (n_hid, n_out)),
            "by": np.zeros(n_out),
        }
        for k in self.params:
            self.params[k] = self.params[k].astype(dtype)

    def forward(self, x):
        P = self.params
        T = x.shape[0]
        h = np.zeros((T + 1, self.H), dtype=P["Wxh"].dtype)
        for t in range(T):
            h[t + 1] = np.tanh(x[t] @ P["Wxh"] + h[t] @ P["Whh"] + P["bh"])
        logits = h[T] @ P["Why"] + P["by"]
        logits = logits - logits.max()
        e = np.exp(logits)
        return e / e.sum(), h

    def loss(self, x, y):
        p, _ = self.forward(x)
        return -np.log(p[y] + 1e-12)

    def loss_and_grads(self, x, y):
        """Backpropagation Through Time."""
        P = self.params
        T = x.shape[0]
        p, h = self.forward(x)
        loss = -np.log(p[y] + 1e-12)
        g = {k: np.zeros_like(v) for k, v in P.items()}

        dlogits = p.copy()
        dlogits[y] -= 1.0
        g["Why"] = np.outer(h[T], dlogits)
        g["by"] = dlogits
        dh = dlogits @ P["Why"].T

        for t in range(T - 1, -1, -1):
            dz = dh * (1.0 - h[t + 1] ** 2)
            g["Wxh"] += np.outer(x[t], dz)
            g["Whh"] += np.outer(h[t], dz)
            g["bh"] += dz
            dh = dz @ P["Whh"].T
        return loss, g

    def predict(self, x):
        return int(np.argmax(self.forward(x)[0]))


def gradient_check(model, x, y, eps=1e-5, n_samples_per_param=8, seed=0):
    """Centred finite differences compared with the analytic BPTT gradients."""
    rng = np.random.default_rng(seed)
    _, grads = model.loss_and_grads(x, y)
    print(f"{'param':<6}{'max rel err':>14}{'mean rel err':>15}")
    worst = 0.0
    for name, W in model.params.items():
        flat_idx = rng.choice(W.size, size=min(n_samples_per_param, W.size), replace=False)
        errs = []
        for fi in flat_idx:
            idx = np.unravel_index(fi, W.shape)
            old = W[idx]
            W[idx] = old + eps
            lp = model.loss(x, y)
            W[idx] = old - eps
            lm = model.loss(x, y)
            W[idx] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[name][idx]
            errs.append(abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
        print(f"{name:<6}{max(errs):>14.2e}{np.mean(errs):>15.2e}")
        worst = max(worst, max(errs))
    print("PASS" if worst < 1e-5 else "CHECK YOUR GRADIENTS",
          f"(worst relative error = {worst:.2e}; < 1e-5 is good)")
    return worst


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def clip_global_norm(grads, max_norm=5.0):
    total = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    if total > max_norm:
        for k in grads:
            grads[k] *= max_norm / (total + 1e-12)
    return total


def evaluate(model, X, y):
    preds = np.array([model.predict(x) for x in X])
    return (preds == y).mean(), preds


def train(model, Xtr, ytr, Xva, yva, epochs=30, batch=16, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    opt = Adam(model.params, lr=lr)
    hist = {"loss": [], "train_acc": [], "val_acc": [], "grad_norm": []}
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(Xtr))
        ep_loss, norms = 0.0, []
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            acc = {k: np.zeros_like(v) for k, v in model.params.items()}
            for i in idx:
                l, g = model.loss_and_grads(Xtr[i], ytr[i])
                ep_loss += l
                for k in acc:
                    acc[k] += g[k] / len(idx)
            norms.append(clip_global_norm(acc))
            opt.step(model.params, acc)
        tr_acc, _ = evaluate(model, Xtr, ytr)
        va_acc, _ = evaluate(model, Xva, yva)
        hist["loss"].append(ep_loss / len(Xtr))
        hist["train_acc"].append(tr_acc)
        hist["val_acc"].append(va_acc)
        hist["grad_norm"].append(np.mean(norms))
        print(f"epoch {ep:3d} | loss {hist['loss'][-1]:.4f} | "
              f"train {tr_acc:.3f} | val {va_acc:.3f} | |g| {hist['grad_norm'][-1]:.2f}")
    return hist


def plot_training(hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(range(1, len(hist["loss"]) + 1), hist["loss"])
    ax[0].set_title("Train loss")
    ax[0].set_xlabel("epoch")
    ax[1].plot(range(1, len(hist["train_acc"]) + 1), hist["train_acc"], label="train")
    ax[1].plot(range(1, len(hist["val_acc"]) + 1), hist["val_acc"], label="val")
    ax[1].set_title("Accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    show_and_save(path)


def plot_hidden_evolution(model, X, y, path, digits=(0, 3, 7)):
    n = len(digits)
    fig = plt.figure(figsize=(4.2 * (n + 1) + 1.2, 3.8))
    gs = fig.add_gridspec(1, n + 3, width_ratios=[1] * n + [0.05, 0.15, 1.15], wspace=0.35)
    axes = [fig.add_subplot(gs[0, i]) for i in range(n)] + [fig.add_subplot(gs[0, n + 2])]
    cax = fig.add_subplot(gs[0, n])
    trajs = []
    for ax, d in zip(axes, digits):
        i = int(np.where(y == d)[0][0])
        p, h = model.forward(X[i])
        im = ax.imshow(h[1:].T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1, origin="lower")
        ax.set_title(f"digit {d} (pred {int(p.argmax())})")
        ax.set_xlabel("time step")
        ax.set_ylabel("hidden unit")
        trajs.append((d, h[1:]))
    fig.colorbar(im, cax=cax)
    cax.set_title("h_t", fontsize=9)
    allh = np.concatenate([t for _, t in trajs], axis=0)
    mu = allh.mean(0)
    _, _, Vt = np.linalg.svd(allh - mu, full_matrices=False)
    for d, h in trajs:
        z = (h - mu) @ Vt[:2].T
        axes[-1].plot(z[:, 0], z[:, 1], "-o", ms=3, label=f"digit {d}")
        axes[-1].annotate("start", z[0], fontsize=7)
    axes[-1].set_title("Hidden trajectory (PCA)")
    axes[-1].legend()
    fig.suptitle("Hidden-state evolution", y=1.03)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close("all")


def plot_gradient_flow(model, x, y, path):
    P = model.params
    T = x.shape[0]
    p, h = model.forward(x)
    dl = p.copy()
    dl[y] -= 1
    dh = dl @ P["Why"].T
    norms = [np.linalg.norm(dh)]
    for t in range(T - 1, 0, -1):
        dz = dh * (1 - h[t + 1] ** 2)
        dh = dz @ P["Whh"].T
        norms.append(np.linalg.norm(dh))
    plt.figure(figsize=(5, 3.5))
    plt.semilogy(range(T, T - len(norms), -1), norms)
    plt.xlabel("time step t")
    plt.ylabel(r"$\|\partial L/\partial h_t\|$")
    plt.title("Gradient norm through time (BPTT)")
    show_and_save(path)


def plot_confusion(y_true, y_pred, path):
    cm = np.zeros((10, 10), int)
    for a, b in zip(y_true, y_pred):
        cm[a, b] += 1
    plt.figure(figsize=(5.5, 4.8))
    plt.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar()
    plt.xlabel("predicted digit")
    plt.ylabel("true digit")
    plt.xticks(range(10))
    plt.yticks(range(10))
    plt.title("Spoken digit confusion matrix (test)")
    show_and_save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="prepared MFCC .npz file (keys X, y [, X_test, y_test])")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic MFCC-like data (offline test)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    a, _ = ap.parse_known_args()

    if a.synthetic:
        print("Using synthetic MFCC-like data.")
        X, y = make_synthetic_mfcc(seed=a.seed)
        Xte, yte = None, None
    else:
        data_file = a.data
        if data_file is None:
            data_file = out_path("spoken_digits_mfcc.npz")
            try:
                prepare_fsdd_mfcc(data_file)
            except Exception as exc:
                print(f"Could not prepare the spoken digit dataset ({exc}).")
                print("Falling back to synthetic MFCC-like data.")
                data_file = None
        if data_file:
            print(f"Loading MFCC sequences from {data_file}")
            X, y, Xte, yte = load_mfcc(data_file)
        else:
            X, y = make_synthetic_mfcc(seed=a.seed)
            Xte, yte = None, None

    if Xte is None:
        X, y, Xte, yte = stratified_split(X, y, 0.2, a.seed)
    Xtr, ytr, Xva, yva = stratified_split(X, y, 0.15, a.seed)
    Xtr, Xva, Xte = standardize(Xtr, Xva, Xte)
    n_mfcc = Xtr[0].shape[1]
    lens = [len(s) for s in Xtr]
    print(f"train {len(Xtr)} | val {len(Xva)} | test {len(Xte)} | n_mfcc {n_mfcc} | "
          f"frames per sequence {min(lens)}-{max(lens)}")

    print("\n=== Numerical gradient check ===")
    chk = VanillaRNN(n_mfcc, 8, 10, seed=1)
    gradient_check(chk, Xtr[0][:12], ytr[0])

    print("\n=== Training ===")
    model = VanillaRNN(n_mfcc, a.hidden, 10, seed=a.seed)
    hist = train(model, Xtr, ytr, Xva, yva, epochs=a.epochs, lr=a.lr, seed=a.seed)

    te_acc, preds = evaluate(model, Xte, yte)
    print(f"\nTEST accuracy: {te_acc:.3f}")
    plot_training(hist, out_path("training_curves.png"))
    plot_hidden_evolution(model, Xte, yte, out_path("hidden_states.png"))
    plot_gradient_flow(model, Xte[0], yte[0], out_path("gradient_flow.png"))
    plot_confusion(yte, preds, out_path("confusion.png"))
    print("Saved: training_curves.png hidden_states.png gradient_flow.png confusion.png")
    print("PROGRAM FINISHED.")


if __name__ == "__main__":
    main()
