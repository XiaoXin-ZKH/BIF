"""
Drugs-specific IterableDataset + shard pipeline.

This package is independent from the original project files and does not replace:
- datasets/geom_drugs.py
- builders/builders.py
- scripts/train_bif.py

Version: qm9-aligned
Key alignment:
- eig_vals is processed exactly like QM9Dataset:
  eig_vals = item["eig_vals"][:n_eigenfuncs]
  zero_val padding when num_nodes <= n_eigenfuncs
"""
