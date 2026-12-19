"""Exercise the existing audio binary dependency on CPU before GPU serving."""
import json
import torch
import torchaudio

wave=torch.linspace(-0.1,0.1,16000).unsqueeze(0)
features=torchaudio.compliance.kaldi.fbank(wave,num_mel_bins=80,sample_frequency=16000)
assert features.shape[1]==80 and torch.isfinite(features).all()
print(json.dumps({"torch":torch.__version__,"torchaudio":torchaudio.__version__,
                  "cpu_fbank_shape":list(features.shape),"finite":True}))
