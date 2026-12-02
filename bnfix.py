# Recompute BatchNorm running statistics for averaged weights (standard step after weight averaging).
import sys, numpy as np, torch, cv2
sys.path.insert(0, '/home/claude/dfu/scripts'); import model as M, train_utils as T
torch.set_num_threads(2)
X = np.load('/home/claude/dfu/cache_train_X.npy', mmap_mode='r'); Y = np.load('/home/claude/dfu/cache_train_Y.npy', mmap_mode='r')
net = M.build(False); net.load_state_dict(torch.load(sys.argv[1], map_location='cpu'))
for m in net.modules():
    if isinstance(m, torch.nn.BatchNorm2d): m.reset_running_stats(); m.momentum = None
net.train(); rng = np.random.default_rng(9); idx = rng.choice(len(X), 600, replace=False)
with torch.no_grad():
    for i in range(0, 600, 12): pairs = [T.aug(np.asarray(X[j]), np.asarray(Y[j]), 320, rng) for j in idx[i:i + 12]]; net(T.to_t([p[0] for p in pairs]))
torch.save(net.state_dict(), sys.argv[2]); print('bn recomputed ->', sys.argv[2])
