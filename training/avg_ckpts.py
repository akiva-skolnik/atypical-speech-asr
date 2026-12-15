"""Average the state_dicts of several NeMo .ckpt files -> one .ckpt (same format). Usage: avg_ckpts.py out.ckpt a.ckpt b.ckpt ..."""
import sys, torch
out, ins = sys.argv[1], sys.argv[2:]
avg = None
for p in ins:
    sd = torch.load(p, map_location='cpu', weights_only=False)['state_dict']
    if avg is None: avg = {k: v.clone().double() if v.is_floating_point() else v.clone() for k, v in sd.items()}
    else:
        for k, v in sd.items():
            if v.is_floating_point(): avg[k] += v.double()
for k, v in avg.items():
    if v.is_floating_point(): avg[k] = (v / len(ins)).float()
torch.save({'state_dict': avg}, out); print('averaged', len(ins), '->', out)
