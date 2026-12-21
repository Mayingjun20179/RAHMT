import torch

from DATA.Get_data import GetData as _GetData

SYNERGY_THRESHOLD = 10.0


class GetData(_GetData):

    def __init__(self, root, device='cuda', threshold=SYNERGY_THRESHOLD):
        super().__init__(root, device=device)
        self.threshold = float(threshold)

        self.synergy_tensor = (self.synergy_tensor > self.threshold).float()
        uniq = torch.unique(self.synergy_tensor)
        if not torch.all((uniq == 0) | (uniq == 1)):
            raise ValueError(
                f'Synergy label binarization failed: found values other than 0/1: {uniq.tolist()[:8]}')

        pos = float(self.synergy_tensor.sum().item())
        tot = float((self.synergy_mask > 0).sum().item())
        if tot > 0:
            print(f'  [Labels] synergy >{self.threshold:g}: positives {int(pos):,}'
                  f'/{int(tot):,} ({pos / tot * 100:.2f}%)  '
                  f'(single-drug RI labels remain continuous)', flush=True)
