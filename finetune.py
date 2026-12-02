# Stage 2: short, low-LR fine-tune on foot-ulcer sources (FUSeg train + AZH + healthy skin) from the 512 px cache.
# The internal FUSeg check images are excluded; FUSeg validation (the test set) is never touched.
import json, os, sys, time, numpy as np, cv2, torch
sys.path.insert(0, '/home/claude/dfu/scripts')
import model as M
import train_utils as T
torch.set_num_threads(2); cv2.setNumThreads(1)
R = '/home/claude/dfu/run'; init = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 6; RES = int(sys.argv[3]) if len(sys.argv) > 3 else 320
X = np.load('/home/claude/dfu/cache512_train_X.npy', mmap_mode='r'); Y = np.load('/home/claude/dfu/cache512_train_Y.npy', mmap_mode='r')
man = json.load(open('/home/claude/dfu/manifest_clean.json')); src = np.array([r['src'] for r in man['train']])
ival = np.array(json.load(open(R + '/split.json'))['internal_val'])
pool = np.setdiff1d(np.where(np.isin(src, ['fuseg', 'azh', 'azh_neg']))[0], ival)
net = M.build(False); net.load_state_dict(torch.load(init, map_location='cpu')); net = net.to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4); BS = 12; steps = int(np.ceil(len(pool) / BS))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps, eta_min=1e-6)
log = open(R + '/finetune.log', 'a'); print(f'start from {init}, {len(pool)} images, {EPOCHS} epochs at {RES}', file=log, flush=True)
for ep in range(EPOCHS):
    rng = np.random.default_rng(500 + ep); order = rng.permutation(pool); t0 = time.time(); tl = 0.; net.train()
    for b in range(steps):
        idx = order[b * BS:(b + 1) * BS]; pairs = [T.aug(np.asarray(X[j]), np.asarray(Y[j]), RES, rng) for j in idx]
        x = T.to_t([p[0] for p in pairs]); y = torch.from_numpy(np.stack([p[1] for p in pairs]).astype(np.float32))[:, None]
        l = T.loss_fn(net(x), y); opt.zero_grad(); l.backward(); opt.step(); sched.step(); tl += l.item()
    torch.save(net.state_dict(), f'{R}/ft{ep}.pt'); print(f'FT {ep} loss {tl / steps:.4f} {time.time() - t0:.0f}s', file=log, flush=True)
print('DONE', file=log, flush=True)
