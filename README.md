# time\_marching\_elm\_masters

This will contain all code associated with the master's project undertaken at UA regarding Time-Marching ELM for solving the Allen-Cahn equation presented in the DeepXDE documentation. This code will not be continuously updated, and the current state should be compatible with XPU, CUDA, and CPU pytorch.



The files are as follows:

All files have same root name of "allen\_cahn\_wo\_strict\_bnds\_wt", which literally means: Allen-Cahn without strictly defined boundary conditions (to remain as generalized as possible) and wt meaning weights were applied where appropriate.



Additional file name flag meanings:

ic: utilize the raw data to retrieve initial condition similar to the DeepXDE approach

im: this indicate file is implementing implicit euler scheme

Last Updated:
December 30, 2026
