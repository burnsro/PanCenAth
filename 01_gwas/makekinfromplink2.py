import numpy as np, h5py

K   = np.loadtxt('kin.mibs')
ids = np.loadtxt('kin.mibs.id', dtype=str, usecols=0)

with h5py.File('PanGen_athonly_kinship_ibs_binary_mac5.h5py', 'w') as f:
    f.create_dataset('kinship', data=K)
    f.create_dataset('accessions', data=ids.astype('S'))
