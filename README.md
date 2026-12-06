# EEE 6516 midterm: teleportation over |Φ⁻⟩ (family T)

Simulation study for the EEE 6516 Quantum Computing midterm assignment
(Parmith Utsho, 0426062362): quantum teleportation over the Bell pair
|Φ⁻⟩, with an exact check, sampled runs and a depolarising-noise study.

## Files

- `midterm.py`: the simulation program
- `eee6516_helpers.py`: course helper functions (unchanged)
- `0426062362-midterm-report.pdf`: the report
- `report/`: LaTeX source of the report (`assignment-report.tex`,
  `references.bib`, the course style `eee6516report.sty`, and `figures/`)

## Running the code

Python 3.12 with Qiskit 2.5.2, Qiskit Aer 0.17.2, NumPy, Matplotlib and
pylatexenc. With both Python files in the same folder:

```
python midterm.py
```

This prints every number in the report (with the package versions and the
seed of every run) and writes the figures `circuit_dynamic.pdf`,
`circuit_deferred.pdf`, `error_vs_shots.png` and `fidelity_vs_noise.png`.

## Building the report

Compile `report/assignment-report.tex` with pdfLaTeX and Biber, for example
`latexmk -pdf assignment-report.tex`.

The skeleton, helper and report template are by Sajid Muhaimin Choudhury
(all rights reserved).
