import os
import numpy as np
from PIL import Image
import re

WHITE = (255, 255, 255)
WHITE_GRAY = 255

SIGN_NAMES = {
    0: "All Directions",
    1: "Closed Road",
    2: "To the Right",
    3: "To the Left",
    4: "Keep Straight",
    5: "Turn Right",
    6: "Turn Left",
    7: "U-Turn",
    8: "Pass to the right",
    9: "Pass to the left"
}

KERNELS = [
    np.array([[1, 1, 1],
              [0, 0, 0],
              [-1, -1, -1]], dtype=np.float32),

    np.array([[1, 0, -1],
              [1, 0, -1],
              [1, 0, -1]], dtype=np.float32),

    np.array([[2, 1, 0],
              [1, 0, -1],
              [0, -1, -2]], dtype=np.float32),

    np.array([[0, 1, 2],
              [1, 0, -1],
              [2, -1, 0]], dtype=np.float32),

    np.array([[1, 1, 1],
              [1, -8, 1],
              [1, 1, 1]], dtype=np.float32),

    np.array([[0, -1, 0],
              [-1, 4, -1],
              [0, -1, 0]], dtype=np.float32),

    np.array([[1, -2, 1],
              [-2, 4, -2],
              [1, -2, 1]], dtype=np.float32),

    np.array([[1, 1, -1],
              [1, 0, -1],
              [1, -1, -1]], dtype=np.float32),

    np.array([[1, -1, 1],
              [-1, 1, -1],
              [1, -1, 1]], dtype=np.float32),

    np.array([[2, -1, 0],
              [-1, 0, 1],
              [0, 1, 2]], dtype=np.float32),

    np.array([[1, 2, 1],
              [0, 0, 0],
              [-1, -2, -1]], dtype=np.float32),

    np.array([[-1, 0, 1],
              [-2, 0, 2],
              [-1, 0, 1]], dtype=np.float32),

    (1.0 / 16.0) * np.array([[1, 2, 1],
                              [2, 4, 2],
                              [1, 2, 1]], dtype=np.float32),

    np.array([[0, -1, 0],
              [-1, 5, -1],
              [0, -1, 0]], dtype=np.float32)
]

if not os.path.exists('./imagesV2'):
    os.mkdir('./imagesV2')

def rotate(image, angle, cls, idx):
    """
    Safe rotation with RGB mode & white background.
    """
    img = Image.open(image).convert("RGB")
    rotated = img.rotate(-angle, resample=Image.Resampling.BICUBIC, fillcolor=WHITE)
    rotated.save(f'./imagesV2/{cls}_{idx}.png')


def convertToMatrix(image):
    img = Image.open(image).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    H, W = arr.shape
    return arr, H, W


def binarizeMatrix(normalized_matrix):
    t = normalized_matrix.mean() + 0.1
    t = min(max(t, 0.3), 0.8)
    return np.where(normalized_matrix >= t, 1.0, 0.0)


def randomRotation(image, angle_range, cls, idx):
    img = Image.open(image).convert("RGB")
    angle = np.random.uniform(-angle_range, angle_range)
    rotated = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=WHITE)
    rotated.save(f'./imagesV2/{cls}_{idx}.png')


def scaling(image, scale_factor, cls, idx):
    """
    Scale around center using RGB & white padding.
    """
    img = Image.open(image).convert("RGB")
    w, h = img.size

    new_w = int(w * scale_factor)
    new_h = int(h * scale_factor)

    resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (w, h), WHITE)

    x_offset = (w - new_w) // 2
    y_offset = (h - new_h) // 2

    canvas.paste(resized, (x_offset, y_offset))
    canvas.save(f'./imagesV2/{cls}_{idx}.png')

def upRightShift(image, udShift, sideShift, cls, idx):
    m, H, W = convertToMatrix(image)
    shifted = np.ones((H, W), dtype=np.float32)
    ud = min(udShift, H)
    sd = min(sideShift, W)
    if ud < H and sd < W:
        shifted[:H - ud, :W - sd] = m[ud:, sd:]
    Image.fromarray((shifted * 255).astype(np.uint8)).save(f"./imagesV2/{cls}_{idx}.png")


def downLeftShift(image, udShift, sideShift, cls, idx):
    m, H, W = convertToMatrix(image)
    shifted = np.ones((H, W), dtype=np.float32)
    ud = min(udShift, H)
    sd = min(sideShift, W)
    if ud < H and sd < W:
        shifted[ud:, :W - sd] = m[:H - ud, sd:]
    Image.fromarray((shifted * 255).astype(np.uint8)).save(f"./imagesV2/{cls}_{idx}.png")


def nXShift(image, sideShift, cls, idx):
    m, H, W = convertToMatrix(image)
    shifted = np.ones((H, W), dtype=np.float32)
    sd = min(sideShift, W)
    if sd < W:
        shifted[:, :W - sd] = m[:, sd:]
    Image.fromarray((shifted * 255).astype(np.uint8)).save(f"./imagesV2/{cls}_{idx}.png")


def pYShift(image, udShift, cls, idx):
    m, H, W = convertToMatrix(image)
    shifted = np.ones((H, W), dtype=np.float32)
    ud = min(udShift, H)
    if ud < H:
        shifted[:H - ud, :] = m[ud:, :]
    Image.fromarray((shifted * 255).astype(np.uint8)).save(f"./imagesV2/{cls}_{idx}.png")


def addNoiseVersion(image, cls, idx):
    img = Image.open(image).convert("L")
    arr = np.array(img, dtype=np.float32)
    arr += np.random.normal(0, 7, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(f"./imagesV2/{cls}_{idx}.png")


def makeversions():
    start_index = 0
    target_per_class = 1000

    for i in range(10):
        src = f'./TrainingImages/{i}_0.png'
        if not os.path.exists(src):
            continue

        counter = start_index + i * target_per_class
        end_counter = counter + target_per_class

        for j in range(1, 5):
            if counter >= end_counter: break
            downLeftShift(src, j, j, i, counter); counter += 1

        for j in range(1, 5):
            if counter >= end_counter: break
            nXShift(src, j, i, counter); counter += 1

        for j in range(1, 5):
            if counter >= end_counter: break
            pYShift(src, j, i, counter); counter += 1

        for j in range(80):
            if counter >= end_counter: break
            rotate(src, j * 0.2, i, counter); counter += 1
            if counter >= end_counter: break
            rotate(src, -j * 0.2, i, counter); counter += 1

        for _ in range(300):
            if counter >= end_counter: break
            randomRotation(src, 8, i, counter); counter += 1

        for _ in range(300):
            if counter >= end_counter: break
            scale = np.random.uniform(0.9, 1.1)
            scaling(src, scale, i, counter); counter += 1

        for _ in range(250):
            if counter >= end_counter: break
            addNoiseVersion(src, i, counter); counter += 1

    print("Generated augmented images into ./imagesV2")

def applingKernel(inputMatrix, kernel):
    h, w = inputMatrix.shape
    kh, kw = kernel.shape
    oh = h - kh + 1
    ow = w - kw + 1
    if oh <= 0 or ow <= 0:
        return np.zeros((0, 0), dtype=np.float32)
    out = np.zeros((oh, ow), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            region = inputMatrix[i:i + kh, j:j + kw]
            out[i, j] = np.sum(region * kernel)
    return out


def maxPooling(M, size=2, stride=2):
    h, w = M.shape
    if h < size or w < size:
        return np.zeros((0, 0), dtype=np.float32)
    oh = (h - size) // stride + 1
    ow = (w - size) // stride + 1
    if oh <= 0 or ow <= 0:
        return np.zeros((0, 0), dtype=np.float32)
    out = np.zeros((oh, ow), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            patch = M[i * stride:i * stride + size, j * stride:j * stride + size]
            out[i, j] = np.max(patch)
    return out


def extractFeatures(binary):
    feats = []
    for k in KERNELS:
        c1 = applingKernel(binary, k)
        if c1.size == 0:
            continue
        r1 = np.maximum(0, c1)
        p1 = maxPooling(r1)
        if p1.size == 0:
            continue

        c2 = applingKernel(p1, k)
        if c2.size == 0:
            continue
        r2 = np.maximum(0, c2)
        p2 = maxPooling(r2)
        if p2.size == 0:
            continue

        feats.extend(p1.flatten())
        feats.extend(p2.flatten())

    feats = np.array(feats, dtype=np.float32)
    norm = np.linalg.norm(feats)
    if norm > 0:
        feats = feats / norm
    return feats

def initializeNN(inp, hid, out):
    W1 = np.random.randn(hid, inp) * np.sqrt(2.0 / inp)
    B1 = np.zeros((hid, 1))
    W2 = np.random.randn(out, hid) * np.sqrt(2.0 / hid)
    B2 = np.zeros((out, 1))
    return W1, B1, W2, B2


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    s = np.sum(e)
    if s == 0:
        return np.ones_like(e) / e.size
    return e / s


def forwardNN(X, W1, B1, W2, B2):
    Z1 = np.dot(W1, X) + B1
    A1 = relu(Z1)
    Z2 = np.dot(W2, A1) + B2
    A2 = softmax(Z2)
    return Z1, A1, A2


def pathTobinaryMatrix(img):
    m, _, _ = convertToMatrix(img)
    return binarizeMatrix(m)


def saveModel(W1, B1, W2, B2, f="model.npz"):
    np.savez(f, W1=W1, B1=B1, W2=W2, B2=B2)


def loadModel(f="model.npz"):
    if not os.path.exists(f):
        raise FileNotFoundError("model.npz not found.")
    d = np.load(f)
    return d["W1"], d["B1"], d["W2"], d["B2"]


def train():
    feats = []
    labels = []

    for i in range(10):
        for folder in ["TrainingImages", "imagesV2"]:
            if not os.path.exists(folder):
                continue
            for name in os.listdir(folder):
                if name.startswith(f"{i}_") and name.endswith(".png"):
                    p = f"{folder}/{name}"
                    b = pathTobinaryMatrix(p)
                    fvec = extractFeatures(b)
                    if fvec.size == 0:
                        continue
                    feats.append(fvec)
                    labels.append(i)

    if len(feats) == 0:
        raise RuntimeError("No training data found.")

    X = np.array(feats, dtype=np.float32)
    Y = np.array(labels, dtype=np.int32)

    W1, B1, W2, B2 = trainNN(X, Y, epochs=80, lr=0.05, hidden_size=128, l2=1e-4)
    saveModel(W1, B1, W2, B2)
    print("Model saved to model.npz")


def trainNN(X, Y, epochs, lr, hidden_size, l2=0.0):
    n, inp = X.shape
    out = 10
    W1, B1, W2, B2 = initializeNN(inp, hidden_size, out)

    base_lr = lr

    for ep in range(epochs):
        lr = base_lr * (0.5 ** (ep // 20))

        idx = np.random.permutation(n)
        for k in idx:
            x = X[k].reshape(-1, 1)
            y = np.zeros((10, 1), dtype=np.float32)
            y[Y[k]] = 1.0

            Z1, A1, A2 = forwardNN(x, W1, B1, W2, B2)

            dZ2 = A2 - y
            dW2 = np.dot(dZ2, A1.T) + l2 * W2
            dB2 = dZ2

            dA1 = np.dot(W2.T, dZ2)
            dZ1 = dA1 * relu_derivative(Z1)
            dW1 = np.dot(dZ1, x.T) + l2 * W1
            dB1 = dZ1

            W2 -= lr * dW2
            B2 -= lr * dB2
            W1 -= lr * dW1
            B1 -= lr * dB1

        print(f"Epoch {ep + 1}/{epochs} - lr={lr:.5f}")

    return W1, B1, W2, B2

def predict(path, weights):
    W1, B1, W2, B2 = weights
    b = pathTobinaryMatrix(path)
    fvec = extractFeatures(b)
    if fvec.size == 0:
        return -1, 0.0
    fvec = fvec.reshape(-1, 1)
    _, _, A2 = forwardNN(fvec, W1, B1, W2, B2)
    A2 = np.asarray(A2).reshape(-1)
    s = np.sum(A2)
    if s == 0:
        A2 = np.ones_like(A2) / A2.size
    else:
        A2 /= s
    pred = int(np.argmax(A2))
    return pred, float(A2[pred])


def test():
    try:
        W1, B1, W2, B2 = loadModel()
    except Exception as e:
        print(e)
        return

    weights = (W1, B1, W2, B2)

    current_directory = os.getcwd()
    test_folder = os.path.join(current_directory, "1000")

    if not os.path.exists(test_folder):
        print("Test folder not found:", test_folder)
        return

    print("Testing from:", test_folder)

    ok = 0
    fail = 0

    for name in sorted(os.listdir(test_folder)):
        match = re.match(r"^(\d+)_(\d+)\.png$", name)
        if not match:
            continue

        true_label = int(match.group(1))
        full = os.path.join(test_folder, name)

        pred, conf = predict(full, weights)

        if pred == true_label:
            print(f"{name} | True={true_label} | Pred={pred} | {conf:.3f} | OK")
            ok += 1
        else:
            print(f"{name} | True={true_label} | Pred={pred} | {conf:.3f} | FAIL")
            fail += 1

    total = ok + fail
    if total == 0:
        print("\nNo valid test images found.")
        return

    acc = ok / total * 100.0
    print(f"\nCorrect: {ok}/{total}")
    print(f"Accuracy: {acc:.2f}%")

#train()

test()
