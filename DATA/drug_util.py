import os
import re

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import ChemicalFeatures, MACCSkeys
from rdkit.Chem.BRICS import FindBRICSBonds


def get_MACCS(smiles):
    m = Chem.MolFromSmiles(smiles)
    arr = np.zeros((1,), np.float32)
    fp = MACCSkeys.GenMACCSKeys(m)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


RDLogger.DisableLog("rdApp.*")


_FDEF = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
_FACTORY = ChemicalFeatures.BuildFeatureFactory(_FDEF)

ATOM_DIM = 42
PHARM_DIM = 194
BOND_DIM = 14
REAC_DIM = 34
JUNC_DIM = ATOM_DIM + PHARM_DIM

ELEMENTS = [35, 6, 7, 8, 9, 15, 16, 17, 53]
ATOM_FEATURES = {
    "atomic_num": ELEMENTS,
    "degree": [0, 1, 2, 3, 4, 5],
    "formal_charge": [-1, -2, 1, 2, 0],
    "chiral_tag": [0, 1, 2, 3],
    "num_Hs": [0, 1, 2, 3, 4],
    "hybridization": [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ],
}


def _onek(value, choices):
    enc = [0] * (len(choices) + 1)
    enc[choices.index(value) if value in choices else -1] = 1
    return enc


def atom_features(atom):
    feats = []
    feats.extend(_onek(atom.GetAtomicNum(), ATOM_FEATURES["atomic_num"]))
    feats.extend(_onek(atom.GetTotalDegree(), ATOM_FEATURES["degree"]))
    feats.extend(_onek(atom.GetFormalCharge(), ATOM_FEATURES["formal_charge"]))
    feats.extend(_onek(int(atom.GetChiralTag()), ATOM_FEATURES["chiral_tag"]))
    feats.extend(_onek(int(atom.GetTotalNumHs()), ATOM_FEATURES["num_Hs"]))
    feats.extend(_onek(int(atom.GetHybridization()), ATOM_FEATURES["hybridization"]))
    feats.append(1 if atom.GetIsAromatic() else 0)
    feats.append(atom.GetMass() * 0.01)
    return feats


def bond_features(bond):
    if bond is None:
        feats = [0] * BOND_DIM
        feats[0] = 1
        return feats

    bt = bond.GetBondType()
    feats = [
        0,
        bt == Chem.rdchem.BondType.SINGLE,
        bt == Chem.rdchem.BondType.DOUBLE,
        bt == Chem.rdchem.BondType.TRIPLE,
        bt == Chem.rdchem.BondType.AROMATIC,
        bond.GetIsConjugated(),
        bond.IsInRing(),
    ]
    feats.extend(_onek(int(bond.GetStereo()), list(range(6))))
    return feats


def pharm_property_types(mol):
    types = [k.split(".")[1] for k in _FACTORY.GetFeatureDefs().keys()]
    feats = {f.GetType() for f in _FACTORY.GetFeaturesForMol(mol)}
    onehot = [1 if t in feats else 0 for t in types]
    return onehot


def brics_bond_feature(action):
    def idx(a):
        return 7 if a in ("7a", "7b") else int(a)


    feats = [0] * 34
    feats[idx(action[0])] = 1
    feats[17 + idx(action[1])] = 1
    return feats


def fragment_feats(mol):
    break_bonds = []
    for (a, b), _ in FindBRICSBonds(mol):
        bond = mol.GetBondBetweenAtoms(int(a), int(b))
        if bond is not None:
            break_bonds.append(bond.GetIdx())

    tmp = mol if not break_bonds else Chem.FragmentOnBonds(mol, break_bonds,
                                                           addDummies=False)
    frags = Chem.GetMolFrags(tmp)

    atom2frag, frag_feat = {}, {}
    for pid, frag_idx in enumerate(frags):
        for atom_idx in frag_idx:
            atom2frag[atom_idx] = pid
        try:
            sub = Chem.MolFromSmiles(Chem.MolFragmentToSmiles(mol, frag_idx))
            macss = list(MACCSkeys.GenMACCSKeys(sub))
            pharm = pharm_property_types(sub)
        except Exception:
            macss = [0] * 167
            pharm = [0] * 27
        frag_feat[pid] = macss + pharm
    return atom2frag, frag_feat


def brics_pairs(mol):
    pairs = []
    for (a, b), rule in FindBRICSBonds(mol):
        ai, bi = int(a), int(b)
        pairs.append(((ai, bi), brics_bond_feature([rule[0], rule[1]])))
        pairs.append(((bi, ai), brics_bond_feature([rule[1], rule[0]])))
    return pairs


def mol_to_hetero(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles!r}")

    atom2frag, frag_feat = fragment_feats(mol)
    pairs = brics_pairs(mol)

    n_atom = mol.GetNumAtoms()
    n_pharm = len(frag_feat)


    bond_src, bond_dst, bond_attr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = bond_features(bond)
        bond_src += [i, j]
        bond_dst += [j, i]
        bond_attr += [f, f]


    reac_src, reac_dst, reac_attr = [], [], []
    for (ai, bi), feat in pairs:
        if ai not in atom2frag or bi not in atom2frag:
            continue
        pi, pj = atom2frag[ai], atom2frag[bi]
        if pi == pj:
            continue
        reac_src.append(pi)
        reac_dst.append(pj)
        reac_attr.append(feat)


    brics_atom_pair = {}
    for (ai, bi), feat in pairs:
        brics_atom_pair[(int(ai), int(bi))] = feat
        brics_atom_pair[(int(bi), int(ai))] = feat
    ab_src, ab_dst, ab_attr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = bond_features(bond)
        for a, b in ((i, j), (j, i)):
            ab_src.append(a)
            ab_dst.append(b)
            ab_attr.append(list(f) + list(brics_atom_pair.get((a, b), [0.0] * REAC_DIM)))


    aj_src = list(range(n_atom))
    aj_dst = [atom2frag[i] for i in aj_src]

    graph = {
        "atom_x": torch.tensor([atom_features(a) for a in mol.GetAtoms()],
                               dtype=torch.float32),
        "pharm_x": torch.tensor([frag_feat[k] for k in range(n_pharm)],
                                dtype=torch.float32),
        "bond_edge": torch.tensor([bond_src, bond_dst], dtype=torch.long),
        "bond_attr": torch.tensor(bond_attr, dtype=torch.float32),
        "reac_edge": torch.tensor([reac_src, reac_dst], dtype=torch.long),
        "reac_attr": torch.tensor(reac_attr, dtype=torch.float32),
        "aj_edge": torch.tensor([aj_src, aj_dst], dtype=torch.long),
        "ab_edge": torch.tensor([ab_src, ab_dst], dtype=torch.long),
        "ab_attr": torch.tensor(ab_attr, dtype=torch.float32),
        "n_atom": n_atom,
        "n_pharm": n_pharm,
    }
    return graph


def _normalize_key(value):
    value = "" if pd.isna(value) else str(value).strip().upper()
    return re.sub(r"[^A-Z0-9]+", "", value)


def load_smiles_list(root_d):
    root_d = os.path.abspath(root_d)
    data_root = os.path.dirname(root_d)

    drug_inf = pd.read_csv(os.path.join(root_d, "drug_information.csv"))
    extra = os.path.join(data_root, "single_drug_information_DrugComb.csv")
    if os.path.exists(extra):
        drug_inf = pd.concat([drug_inf, pd.read_csv(extra)], ignore_index=True)

    drug_inf = drug_inf.dropna(subset=["drug", "smiles"]).copy()
    drug_inf["_key"] = drug_inf["drug"].map(_normalize_key)
    drug_inf = (
        drug_inf[drug_inf["_key"] != ""]
        .drop_duplicates("_key")
        .reset_index(drop=True)
    )
    smiles_list = [str(s) for s in drug_inf["smiles"]]
    return smiles_list


_CACHE = {}


def build_hetero_batch(smiles_list, device="cpu", verbose=True):
    key = (len(smiles_list), hash(tuple(smiles_list)))
    if key in _CACHE:
        batch = _CACHE[key]
    else:
        atom_x, pharm_x = [], []
        atom_batch, pharm_batch = [], []
        bond_e, bond_a, reac_e, reac_a, aj_e = [], [], [], [], []
        ab_e, ab_a = [], []
        atom_off = pharm_off = 0

        for did, smi in enumerate(smiles_list):
            g = mol_to_hetero(smi)

            atom_x.append(g["atom_x"])
            pharm_x.append(g["pharm_x"])
            atom_batch.append(torch.full((g["n_atom"],), did, dtype=torch.long))
            pharm_batch.append(torch.full((g["n_pharm"],), did, dtype=torch.long))

            if g["bond_edge"].numel():
                bond_e.append(g["bond_edge"] + atom_off)
                bond_a.append(g["bond_attr"])
            if g["ab_edge"].numel():
                ab_e.append(g["ab_edge"] + atom_off)
                ab_a.append(g["ab_attr"])
            if g["reac_edge"].numel():
                reac_e.append(g["reac_edge"] + pharm_off)
                reac_a.append(g["reac_attr"])


            aj = g["aj_edge"]
            aj_e.append(torch.stack([aj[0] + atom_off, aj[1] + pharm_off]))

            atom_off += g["n_atom"]
            pharm_off += g["n_pharm"]

        def _cat(lst, width, dtype=torch.float32):
            if not lst:
                return torch.zeros((0, width), dtype=dtype)
            return torch.cat(lst, 0)

        batch = {
            "atom_x": torch.cat(atom_x, 0),
            "pharm_x": torch.cat(pharm_x, 0),
            "atom_batch": torch.cat(atom_batch, 0),
            "pharm_batch": torch.cat(pharm_batch, 0),
            "bond_edge": torch.cat(bond_e, 1),
            "bond_attr": _cat(bond_a, BOND_DIM),
            "reac_edge": torch.cat(reac_e, 1),
            "reac_attr": _cat(reac_a, REAC_DIM),
            "aj_edge": torch.cat(aj_e, 1),
            "ab_edge": torch.cat(ab_e, 1),
            "ab_attr": _cat(ab_a, BOND_DIM + REAC_DIM),
            "n_drug": len(smiles_list),
        }
        _CACHE[key] = batch
        if verbose:
            print('[MultiSyn] heterogeneous graph built: %d drugs, %d atoms, %d fragments, '
                  '%d atom bonds, %d BRICS edges'
                  % (len(smiles_list), batch["atom_x"].shape[0],
                     batch["pharm_x"].shape[0], batch["bond_edge"].shape[1],
                     batch["reac_edge"].shape[1]))


    on_device = {}
    for name, value in batch.items():
        on_device[name] = value.to(device) if torch.is_tensor(value) else value
    return on_device
