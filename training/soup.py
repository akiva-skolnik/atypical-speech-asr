"""Weight-average two fine-tuned .nemo models of the same architecture ("model soup").
usage: soup.py <a.nemo> <b.nemo> <alpha> <out.nemo>   -> out = alpha*a + (1-alpha)*b (float tensors; others taken from a)."""
import sys, torch
import nemo.collections.asr as nemo_asr
a, b, alpha, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
ma = nemo_asr.models.ASRModel.restore_from(a, map_location='cpu')
sb = nemo_asr.models.ASRModel.restore_from(b, map_location='cpu').state_dict()
sa = ma.state_dict()
assert sa.keys() == sb.keys(), 'architectures differ'
new = {k: (alpha * v + (1 - alpha) * sb[k]).to(v.dtype) if v.is_floating_point() else v for k, v in sa.items()}
ma.load_state_dict(new)
ma.save_to(out)
print('saved', out, 'alpha', alpha)
