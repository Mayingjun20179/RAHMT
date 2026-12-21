import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GCNConv, GATv2Conv, HypergraphConv,
                                global_max_pool,global_mean_pool)

from utils import reset


ATOM_FEAT_DIM = 42
AB_FEAT_DIM = 48
REAC_FEAT_DIM = 34
PHARM_FEAT_DIM = 194


class HeteroDrugEncoder(nn.Module):

    def __init__(self, output_dim, hid=None):
        super().__init__()
        hid = int(hid or output_dim)


        self.atom_in = nn.Linear(ATOM_FEAT_DIM, hid)
        self.conv1 = GATv2Conv(hid, hid, edge_dim=AB_FEAT_DIM, concat=False)
        self.bn1 = nn.BatchNorm1d(hid)
        self.conv2 = GCNConv(hid, hid)
        self.bn2 = nn.BatchNorm1d(hid)


        self.pharm_in = nn.Linear(PHARM_FEAT_DIM, hid)
        self.reac_conv = GATv2Conv(hid, hid, edge_dim=REAC_FEAT_DIM, concat=False)
        self.bn_p = nn.BatchNorm1d(hid)
        self.p_fuse = nn.Linear(hid * 2, output_dim)

        self.dropout = nn.Dropout(0.3)
        self.act = nn.ReLU()

    def forward(self, batch):

        x = self.atom_in(batch['atom_x'])
        x = self.conv1(x, batch['ab_edge'], batch['ab_attr'])
        x = self.dropout(self.bn1(self.act(x)))
        x = self.conv2(x, batch['bond_edge'])
        x = self.bn2(self.act(x))


        p = self.pharm_in(batch['pharm_x'])
        p = self.reac_conv(p, batch['reac_edge'], batch['reac_attr'])
        p = self.bn_p(self.act(p))


        aj = batch['aj_edge']
        atom_to_pharm = torch.zeros(p.shape[0], x.shape[1],
                                    device=x.device, dtype=x.dtype)
        atom_to_pharm.index_add_(0, aj[1], x[aj[0]])
        p = self.act(p + atom_to_pharm)


        pharm_to_atom = torch.zeros(x.shape[0], p.shape[1],
                                    device=x.device, dtype=p.dtype)
        pharm_to_atom.index_add_(0, aj[0], p[aj[1]])
        x = self.act(x + pharm_to_atom)

        atom_vec = global_max_pool(x, batch['atom_batch'])
        pharm_vec = global_max_pool(p, batch['pharm_batch'])


        fused = torch.cat([atom_vec, pharm_vec], dim=-1)
        return self.p_fuse(fused)


class CellEncoder(nn.Module):

    def __init__(self, dim_cellline, output_dim):
        super().__init__()
        self.fc_cell1 = nn.Linear(dim_cellline, 128)
        self.bn_cell1 = nn.BatchNorm1d(128)
        self.fc_cell2 = nn.Linear(128, output_dim)
        self.bn_cell2 = nn.BatchNorm1d(output_dim)

        self.dropout = nn.Dropout(0.3)
        self.act = nn.ReLU()

    def forward(self, cell_x):
        c = torch.tanh(self.fc_cell1(cell_x))
        c = self.bn_cell1(c)
        c = self.dropout(c)
        c = self.fc_cell2(c)
        cell_vec = self.bn_cell2(self.act(c))

        return cell_vec


class HyperEncoder(nn.Module):

    def __init__(self, args, num_nodes, in_channels, out_channels):
        super().__init__()
        self.num_nodes = num_nodes
        self.nlayer = args.nlayer
        self.node_emb = nn.Embedding(num_nodes, in_channels)


        hidden_dims = []
        width = 256
        for _ in range(max(0, self.nlayer - 1)):
            hidden_dims.append(width)
            width = max(width // 2, out_channels)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for layer in range(1, self.nlayer + 1):
            in_dim = in_channels if layer == 1 else hidden_dims[layer - 2]
            layer_out = out_channels if layer == self.nlayer else hidden_dims[layer - 1]
            self.convs.append(HypergraphConv(in_dim, layer_out))
            if layer != self.nlayer:
                self.bns.append(nn.BatchNorm1d(layer_out))

        self.act = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(0.3)

    def forward(self, edge):
        x = self.node_emb(torch.arange(self.num_nodes, device=edge.device))
        for layer in range(1, self.nlayer + 1):
            x = self.convs[layer - 1](x, edge)
            if layer != self.nlayer:
                x = self.dropout(self.bns[layer - 1](self.act(x)))
            else:
                x = self.act(x)
        return x


SINGLE_INPUT_DIM = 2


class ConcatDecoder(nn.Module):

    def __init__(self, factor_dim, dec_dim):
        super().__init__()
        h1, h2 = dec_dim, dec_dim // 2
        self.fc1 = nn.Linear(factor_dim * 3 + SINGLE_INPUT_DIM, h1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.bn2 = nn.BatchNorm1d(h2)
        self.fc3 = nn.Linear(h2, 1)
        self.dropout = nn.Dropout(0.3)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, drug_a, drug_b, cell, single_cond):


        feature = torch.cat([drug_a, drug_b, cell, single_cond], dim=-1)
        h = self.dropout(self.bn1(self.act(self.fc1(feature))))
        h = self.dropout(self.bn2(self.act(self.fc2(h))))
        prediction = self.fc3(h).squeeze(dim=1)
        return prediction


class SingleDrugHead(nn.Module):

    def __init__(self, factor_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(factor_dim * 2, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, drug_factor, cell_factor, response, mask):

        drug_index, cell_index = torch.where(mask > 0)
        feature = torch.cat([drug_factor[drug_index], cell_factor[cell_index]], dim=-1)
        target = response[drug_index, cell_index]
        prediction = self.net(feature).squeeze(dim=-1)


        single_drug_loss = F.l1_loss(prediction, target)
        return single_drug_loss, prediction, target


class RAHMT(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.drug_num = args.drug_num
        self.cell_num = args.cell_num
        self.factor_dim = int(args.factor_dim)
        self.dec_dim = int(args.dec_dim)


        self.bio_scale = nn.Parameter(torch.zeros(2))


        self.cell_encoder = CellEncoder(
            dim_cellline=args.dim_cline,
            output_dim=self.factor_dim,
        )

        self.hetero_drug_enc = HeteroDrugEncoder(self.factor_dim)
        self.drug_bio_proj = nn.Linear(self.factor_dim, self.factor_dim)
        self.cell_bio_proj = nn.Linear(self.factor_dim, self.factor_dim)


        self.hyper_encoder = HyperEncoder(
            args,
            num_nodes=self.drug_num + self.cell_num,
            in_channels=self.factor_dim,
            out_channels=self.factor_dim,
        )
        self.drug_graph_proj = nn.Linear(self.factor_dim, self.factor_dim)
        self.cell_graph_proj = nn.Linear(self.factor_dim, self.factor_dim)


        self.decoder = ConcatDecoder(self.factor_dim, self.dec_dim)

        self.single_head = SingleDrugHead(self.factor_dim)

        self.reset_parameters()


    def reset_parameters(self):
        reset(self.cell_encoder)
        reset(self.hyper_encoder)
        nn.init.constant_(self.bio_scale, 0.0)

        for layer in (self.drug_bio_proj, self.cell_bio_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        for layer in (self.drug_graph_proj, self.cell_graph_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.single_head.net[-1].weight)
        nn.init.zeros_(self.single_head.net[-1].bias)


    def forward(self, drug_inf, cell_inf, syner_hgraph, index_pre,
                single_drug_response=None, single_drug_mask=None):


        cell_bio = self.cell_encoder(cell_inf['x'])
        drug_bio = self.hetero_drug_enc(drug_inf['hetero'])
        drug_bio = self.drug_bio_proj(drug_bio)
        cell_bio = self.cell_bio_proj(cell_bio)


        embed = self.hyper_encoder(syner_hgraph)
        drug_hyper = self.drug_graph_proj(embed[:self.drug_num])
        cell_hyper = self.cell_graph_proj(embed[self.drug_num:])


        s = torch.sigmoid(self.bio_scale)
        s_drug, s_cell = s[0], s[1]
        drug_factor = (1.0 - s_drug) * drug_hyper + s_drug * drug_bio
        cell_factor = (1.0 - s_cell) * cell_hyper + s_cell * cell_bio


        single = self.single_head(drug_factor, cell_factor,
                                  single_drug_response, single_drug_mask)


        drug_a = drug_factor[index_pre[:, 0]]
        drug_b = drug_factor[index_pre[:, 1]]
        cell = cell_factor[index_pre[:, 2] - self.drug_num]


        s_a = self.single_head.net(torch.cat([drug_a, cell], dim=-1)).squeeze(dim=-1)
        s_b = self.single_head.net(torch.cat([drug_b, cell], dim=-1)).squeeze(dim=-1)
        single_cond = torch.stack([s_a + s_b, (s_a - s_b).abs()], dim=-1)

        prediction = self.decoder(drug_a, drug_b, cell, single_cond)

        return prediction, None, None, single


HATT = RAHMT
