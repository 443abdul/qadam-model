# Wound segmentation for Qadam. Resumable: state is saved every epoch to /home/claude/dfu/run/ckpt.pt.
import json, math, os, time, numpy as np, cv2, torch, torch.nn.functional as F
import model as M
torch.set_num_threads(2); cv2.setNumThreads(1)
R = '/home/claude/dfu/run'; os.makedirs(R, exist_ok=True)
X = np.load('/home/claude/dfu/cache_train_X.npy', mmap_mode='r'); Y = np.load('/home/claude/dfu/cache_train_Y.npy', mmap_mode='r')
man = json.load(open('/home/claude/dfu/manifest_clean.json')); src = np.array([r['src'] for r in man['train']])
rng0 = np.random.default_rng(11)
ival = np.concatenate([rng0.choice(np.where(src == s)[0], n, replace=False) for s, n in [('fuseg', 80), ('wseg', 50), ('azh', 20)]])
itrain = np.setdiff1d(np.arange(len(src)), ival)
json.dump({'internal_val': ival.tolist()}, open(R + '/split.json', 'w'))
EPOCHS, BS = 18, 12
def res_for(ep): return 256 if ep < 12 else 320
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
@torch.no_grad()
def internal_val(net):
    net.eval(); I = U = 0.
    for i in range(0, len(ival), 16):
        idx = ival[i:i + 16]; ims = [cv2.resize(np.asarray(X[j]), (320, 320), interpolation=cv2.INTER_AREA) for j in idx]
        ys = np.stack([cv2.resize(np.asarray(Y[j]), (320, 320), interpolation=cv2.INTER_NEAREST) for j in idx])
        p = (torch.sigmoid(net(to_t(ims)))[:, 0].numpy() > .5)
        I += (p & (ys > 0)).sum(); U += p.sum() + (ys > 0).sum()
    net.train(); return 2 * I / max(U, 1)
net = M.build(True).to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
steps_per = math.ceil(len(itrain) / BS); total = EPOCHS * steps_per
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=total, pct_start=0.06, div_factor=20, final_div_factor=200)
ep0, best = 0, -1
if os.path.exists(R + '/ckpt.pt'):
    ck = torch.load(R + '/ckpt.pt', weights_only=False); net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); ep0, best = ck['epoch'] + 1, ck['best']
log = open(R + '/train.log', 'a')
for ep in range(ep0, EPOCHS):
    rng = np.random.default_rng(1000 + ep); order = rng.permutation(itrain); res = res_for(ep); t0 = time.time(); tl = 0.
    net.train()
    for b in range(steps_per):
        idx = order[b * BS:(b + 1) * BS]
        pairs = [aug(np.asarray(X[j]), np.asarray(Y[j]), res, rng) for j in idx]
        x = to_t([p[0] for p in pairs]); y = torch.from_numpy(np.stack([p[1] for p in pairs]).astype(np.float32))[:, None]
        l = loss_fn(net(x), y); opt.zero_grad(); l.backward(); opt.step(); sched.step(); tl += l.item()
        if b % 50 == 0: print(f'ep {ep} step {b}/{steps_per} loss {tl / (b + 1):.4f} {time.time() - t0:.0f}s', file=log, flush=True)
    d = internal_val(net)
    if d > best: best = d; torch.save(net.state_dict(), R + '/best.pt')
    torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': ep, 'best': best}, R + '/ckpt.pt')
    print(f'EPOCH {ep} res {res} loss {tl / steps_per:.4f} internal_val_dice {d:.4f} best {best:.4f} time {time.time() - t0:.0f}s', file=log, flush=True)
print('DONE', file=log, flush=True)
