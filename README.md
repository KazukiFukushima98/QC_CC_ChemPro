# QC_CC_ChemPro

Code for the manuscript

> K. Fukushima, K. Yagihara, H. Ohno, Y. Fukushima, "Toward quantum-computing-aided process design: Quantum-classical hybrid approaches for conceptual reactor optimization", AIChE Journal (under review).

The scripts build the higher-order unconstrained binary optimization (HOBO) form of the reactor selection problem (R = 2–6 candidate reactors, n bits per continuous variable), obtain its exact minimum, and solve the problem with multibit local search (MLS, hobotan), simulated annealing (SA, OpenJij), a genetic algorithm (GA, DEAP), Gurobi, and the D-Wave hybrid solvers BQM and CQM (through Amplify). They also count the variables of the formulations and the CNOT gates of the QAOA circuit.

This repository contains the code for the computations only. The results are provided as Data S1 in the Supporting Information of the article. Section, equation, and table numbers below are those of the manuscript; numbers with S and Section C are those of the Supporting Information.

## Environment

Python 3.12. The versions used for the manuscript are given in `requirements.txt` and, for `sa_openjij.py`, in `requirements_openjij.txt` (a separate environment).

- **hobotan**: installed from GitHub at the commit given in `requirements.txt`. Its sampler `MIKASAmpler` retrieves its search routine from the developer's server when it is run. An internet connection is therefore required, and the routine may differ from the one used for the manuscript if the developer has changed it. The procedure used is described in Section 2.3. The routine itself is not included in this repository.
- **Gurobi**: a Gurobi license is required.
- **D-Wave hybrid solvers**: accessed through Amplify with a D-Wave Leap token, which is read from `~/.dwave_token` or from the file given by the environment variable `DWAVE_TOKEN_FILE`. Running these scripts uses solver time of your Leap account.
- The computations in the manuscript used an Intel Core i9-13900KF CPU and an NVIDIA GeForce RTX 3080 GPU.

Results are written to `results/`, or to the directory given by `QCCC_RESULTS`. The usage of each script is given at its top. The conditions (R, n, penalty coefficient, number of shots, sweeps, or runs) used for the manuscript are those listed in Data S1.

## Files

| Script | Purpose | Manuscript |
|---|---|---|
| `problem.py` | Parameters of the problem (Eq. 7) and main success criterion | Sections 3.1, 3.3 |
| `hobo_builder.py` | HOBO (Eq. 9) as a polynomial, conversion to a QUBO with Amplify, input of hobotan | Section 3.1 |
| `count_variables.py` | Numbers of variables of the HOBO and the QUBO, number of terms of the HOBO | Section 3.1, Table S1 |
| `hobo_minimum.py` | Exact minimum E_min of Eq. 9 for the 540 conditions | Section 3.1 |
| `mls_hobo.py` | MLS on the HOBO (CPU and GPU; single and double precision) | Sections 4.1, 4.2, Section C |
| `mls_qubo.py` | MLS on the QUBO (Ishikawa-KZFD or substitution) | Section 4.1, Table S4 |
| `export_qubo.py`, `sa_openjij.py` | SA on the HOBO and the QUBO | Sections 4.1, 4.2, Table S4 |
| `ga.py` | GA on the original MINLP with the demand as a penalty term | Sections 4.1, 4.2 |
| `gurobi_minlp.py` | Gurobi on the original MINLP | Sections 3.1, 3.3, 4.1 |
| `gurobi_discretized.py` | Gurobi on the discretized problem, with the demand as a constraint or as a penalty term | Section 4.2, Table S7 |
| `hybrid_bqm.py` | BQM on the QUBO | Section 4.2 |
| `hybrid_cqm.py` | CQM with the demand as a constraint | Sections 4.1, 4.2 |
| `qaoa_circuit.py` | Number of CNOT gates acting on the most frequently used qubit for one QAOA layer | Section 3.5, Table S8 |
