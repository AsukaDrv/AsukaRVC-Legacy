"""
Format: cid is used directly as the index position; aid does not fit, so it is looked up through a dict (about 50k entries)
"""

import os
import logging

logger = logging.getLogger(__name__)

import faiss
import numpy as np

# ########### If these are raw features, save them first
inp_root = r"E:\codes\py39\dataset\mi\2-co256"
npys = []
for name in sorted(list(os.listdir(inp_root))):
    phone = np.load(os.path.join(inp_root, name))
    npys.append(phone)
big_npy = np.concatenate(npys, 0)
logger.debug(big_npy.shape)  # (6196072, 192)#fp32#4.43G
np.save(os.path.join("logs", "big_src_feature_mi.npy"), big_npy)

##################train+add
# big_npy=np.load("/bili-coeus/jupyter/jupyterhub-liujing04/vits_ch/inference_f0/big_src_feature_mi.npy")
logger.debug(big_npy.shape)
index = faiss.index_factory(256, "IVF512,Flat")  # mi
logger.info("Training...")
index_ivf = faiss.extract_index_ivf(index)  #
index_ivf.nprobe = 9
index.train(big_npy)
faiss.write_index(index, os.path.join("logs", "trained_IVF512_Flat_mi_baseline_src_feat.index"))
logger.info("Adding...")
index.add(big_npy)
faiss.write_index(index, os.path.join("logs", "added_IVF512_Flat_mi_baseline_src_feat.index"))
"""
size (all FP32)
big_src_feature 2.95G
    (3098036, 256)
big_emb         4.43G
    (6196072, 192)
big_emb is doubled because features are repeated before pitch is added

"""
