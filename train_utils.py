import numpy as np, cv2, torch, torch.nn.functional as F
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255; STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
def aug(img, msk, out, rng):
    S = img.shape[0]; s = rng.uniform(0.55, 1.0); c = int(S * s)
    if msk.any() and rng.random() < 0.7:
        ys, xs = np.nonzero(msk); k = rng.integers(len(ys)); cy, cx = ys[k], xs[k]
        y0 = int(np.clip(cy - rng.integers(c // 5, 4 * c // 5 + 1), 0, S - c)); x0 = int(np.clip(cx - rng.integers(c // 5, 4 * c // 5 + 1), 0, S - c))
    else: y0, x0 = rng.integers(0, S - c + 1), rng.integers(0, S - c + 1)
    im = cv2.resize(np.ascontiguousarray(img[y0:y0 + c, x0:x0 + c]), (out, out), interpolation=cv2.INTER_AREA)
    m = cv2.resize(np.ascontiguousarray(msk[y0:y0 + c, x0:x0 + c]), (out, out), interpolation=cv2.INTER_NEAREST)
    if rng.random() < .5: im, m = im[:, ::-1], m[:, ::-1]
    if rng.random() < .5: im, m = im[::-1], m[::-1]
    k = rng.integers(4); im, m = np.rot90(im, k), np.rot90(m, k)
    im, m = np.ascontiguousarray(im), np.ascontiguousarray(m)
    if rng.random() < .3:
        A = cv2.getRotationMatrix2D((out / 2, out / 2), rng.uniform(-25, 25), 1.0)
        im = cv2.warpAffine(im, A, (out, out), flags=cv2.INTER_LINEAR, borderValue=0); m = cv2.warpAffine(m, A, (out, out), flags=cv2.INTER_NEAREST, borderValue=0)
    if rng.random() < .8:
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180; hsv[..., 1] *= rng.uniform(.7, 1.3); hsv[..., 2] *= rng.uniform(.7, 1.3)
        im = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    im = im.astype(np.float32)
    if rng.random() < .35:  # darker / browner skin tones (most training photos are lighter skin)
        r = rng.uniform(.55, .9); im *= np.array([r, r * rng.uniform(.8, .95), r * rng.uniform(.7, .9)], np.float32)
    if rng.random() < .4: im = 255 * (im / 255) ** rng.uniform(.75, 1.35)
    if rng.random() < .2: im += rng.normal(0, rng.uniform(2, 8), im.shape)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if rng.random() < .2: im = cv2.GaussianBlur(im, (0, 0), rng.uniform(.5, 1.5))
    if rng.random() < .3:
        ok, b = cv2.imencode('.jpg', im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 90))]); im = cv2.imdecode(b, cv2.IMREAD_COLOR)[..., ::-1]
    return im, m
def to_t(ims): return torch.from_numpy(((np.stack(ims).astype(np.float32) - MEAN) / STD).transpose(0, 3, 1, 2)).contiguous(memory_format=torch.channels_last)
def loss_fn(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y)
    p = torch.sigmoid(logit); inter = (p * y).sum((2, 3)); den = p.sum((2, 3)) + y.sum((2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
    return bce + dice
