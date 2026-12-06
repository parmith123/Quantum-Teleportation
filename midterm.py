# EEE 6516 midterm assignment: family T, teleportation over |Phi->.
# Copyright (c) 2026 Sajid Muhaimin Choudhury. All rights reserved.

"""Your midterm simulation study. Run with:  python midterm.py

Keep eee6516_helpers.py in the same folder. One command must regenerate
every number and figure in your report. Use textbook qubit order
(qubit 0 leftmost) for every bit string you report.
"""

from importlib import metadata

import numpy as np
import matplotlib
matplotlib.use("Agg")                  # write figures to files
import matplotlib.pyplot as plt         # noqa: E402
from qiskit import QuantumCircuit       # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402,F401
from qiskit.quantum_info import Pauli, partial_trace, state_fidelity  # noqa: E402

import eee6516_helpers as hp           # noqa: E402

# ---- 1. Personal parameters (copy exactly from the issued table) ----
STUDENT_ID = "0426062362"
FAMILY = "T"               # T, S, C or B
PARAMS = {"theta": np.pi / 3, "phi": 2 * np.pi / 3, "pair": "Phi-"}
SHOTS = 4000               # issued N
SEED = 55686               # issued seed
P_ERR = 0.02               # issued error rate p

THETA = PARAMS["theta"]
PHI = PARAMS["phi"]

# Seed plan. The parameter sheet says: use SEED for the first run and add 1
# for each further run. Every sampled run in this file has its own seed:
#   Task 3  run (i) Z basis, (ii) X basis, (iii) check bit : SEED + 0, 1, 2
#   Task 3  error against N, N = 100, 1000, 10000          : SEED + 3, 4, 5
#   Task 4  check-bit run at rates 0, p/2, p, 2p           : SEED + 6 ... 9
SEED_RUNS = {"Z": SEED, "X": SEED + 1, "check": SEED + 2}
SEED_SHOTS = SEED + 3
SEED_NOISE = SEED + 6

OUTCOMES = ["00", "01", "10", "11"]        # Alice's m0 m1 (textbook order)
FIG_SHOTS = "error_vs_shots.png"
FIG_NOISE = "fidelity_vs_noise.png"
FIG_DYNAMIC = "circuit_dynamic.pdf"        # Task 2 circuit with if_test
FIG_DEFERRED = "circuit_deferred.pdf"      # its deferred-measurement version


# ---- small helpers used by the task functions ----
def psi_state():
    """|psi> = Rz(phi) Ry(theta)|0> as a one-qubit Statevector."""
    q = QuantumCircuit(1)
    q.ry(THETA, 0)          # Ry acts first ...
    q.rz(PHI, 0)            # ... then Rz (rightmost operator acts first)
    return Statevector(q)


def add_protocol_gates(qc):
    """Gates up to the moment Alice measures (the Task 1 state).

    qubit 0: |psi> (Alice's input)   qubit 1: Alice's half of the pair
    qubit 2: Bob's half of the pair
    """
    # Prepare |psi> on qubit 0.
    qc.ry(THETA, 0)
    qc.rz(PHI, 0)
    # Prepare |Phi-> = (|00> - |11>)/sqrt(2) on qubits 1, 2:
    # H + CNOT give |Phi+> (as in the lectures), then Z on qubit 1 puts
    # the minus sign on |11>.
    qc.h(1)
    qc.cx(1, 2)
    qc.z(1)
    # Alice's Bell-measurement gates (handout): CNOT 0 -> 1, then H on 0.
    qc.cx(0, 1)
    qc.h(0)


def verdict(z):
    """Handout rule: |z| below about 3 counts as agreement."""
    return "agrees" if abs(z) < 3 else "DISAGREES"


def report(name, estimate, predicted, se, n):
    """Print one estimate with its SE, z-score and verdict.

    The SE must come from the PREDICTED value (handout rule). When the
    prediction is exactly 0 or 1 the spread is zero, so instead of a
    z-score we report what was observed.
    """
    if se == 0:
        wrong = round(abs(estimate - predicted) * n)   # shots that differ
        note = ("as predicted: no shot differs" if wrong == 0
                else f"{wrong} shot(s) differ, which the prediction forbids")
        print(f"  {name} = {estimate:.4f}  (predicted {predicted:.4f}, "
              f"SE = 0 because the prediction is exactly {predicted:g}; "
              f"observed {n - wrong} of {n} shots, {note})")
        return
    z = hp.z_score(estimate, predicted, se)
    print(f"  {name} = {estimate:+.4f} +/- {se:.4f}  (predicted "
          f"{predicted:+.4f}, z = {z:+.2f}, {verdict(z)})")


def print_frequencies(label, tb_counts, exact):
    """Print the four m0m1 frequencies of a run (SE from predicted P)."""
    alice = hp.marginal(tb_counts, [0, 1])      # keep only bits m0 m1
    n = sum(alice.values())
    print(f" {label}  (N = {n})")
    for m in OUTCOMES:
        f = alice.get(m, 0) / n
        report(f"P(m0m1 = {m})", f, exact[m],
               hp.se_probability(exact[m], n), n)


def check_fraction(tb_counts):
    """Fraction of check outcomes 0 (Bob's bit, position 2) and shots."""
    bob = hp.marginal(tb_counts, [2])
    n = sum(bob.values())
    return bob.get("0", 0) / n, n


def exact_fidelity(p):
    """Exact probability of check outcome 0 at error rate p (no shot noise).

    exact_probabilities cannot take if_test, so each of Alice's outcomes
    m0m1 is handled separately. After her measurement no gate touches
    qubits 0 and 1, so measuring them at the end gives the same statistics.
    In branch m0m1 Bob's corrections are fixed, so we write exactly the
    gates the if_test would apply (so they receive the same noise), then
    add up P(m0m1, check = 0) over the four branches.
    """
    corrections = predictions()["correction"]
    total = 0.0
    for m in OUTCOMES:
        qc = QuantumCircuit(3)
        add_protocol_gates(qc)
        a, b = corrections[m]                   # X^a, then Z^b
        if a:
            qc.x(2)
        if b:
            qc.z(2)
        qc.rz(-PHI, 2)                          # check rotations
        qc.ry(-THETA, 2)
        total += hp.exact_probabilities(qc, p).get(m + "0", 0.0)
    # Round off floating-point dust (e.g. 1.0000000000002 at p = 0).
    return round(total, 12)


# ---- 2. Tasks ----
def build_circuit(measure=True, bob_basis="none"):
    """Task 2: the teleportation circuit for pair |Phi->.

    measure=True  -> dynamic circuit: Alice measures qubits 0, 1 into
                     clbits 0, 1 mid-circuit; Bob corrects with if_test;
                     Bob's qubit is measured into clbit 2.
    measure=False -> deferred-measurement version (no measurements): each
                     classically controlled gate becomes a controlled gate.

    bob_basis chooses what Bob does before his measurement (Task 3):
      "none" or "Z" : nothing (Z basis)
      "X"           : H, so measuring gives the X basis
      "check"       : undo the preparation, Rz(-phi) then Ry(-theta)
    """
    qc = QuantumCircuit(3, 3) if measure else QuantumCircuit(3)
    add_protocol_gates(qc)

    # Bob's correction from Task 1: X^m1, then Z^(1 - m0).
    if measure:
        qc.measure([0, 1], [0, 1])                 # m0 -> clbit 0, m1 -> clbit 1
        with qc.if_test((qc.clbits[1], 1)):        # X if m1 = 1
            qc.x(2)
        with qc.if_test((qc.clbits[0], 0)):        # Z if m0 = 0
            qc.z(2)
    else:
        qc.cx(1, 2)                                # X controlled by qubit 1 = 1
        qc.cz(0, 2, ctrl_state=0)                  # Z controlled by qubit 0 = 0

    # Bob's measurement basis.
    if bob_basis == "X":
        qc.h(2)
    elif bob_basis == "check":
        qc.rz(-PHI, 2)
        qc.ry(-THETA, 2)

    if measure:
        qc.measure(2, 2)
    return qc


def draw_circuits():
    """Task 2: save the dynamic and the deferred-measurement circuits as PDFs.

    Needs the package pylatexenc (pip install pylatexenc) for the
    matplotlib circuit drawer.
    """
    circuits = [
        (build_circuit(measure=True), FIG_DYNAMIC,
         "Dynamic circuit: mid-circuit measurement, then if_test corrections"),
        (build_circuit(measure=False), FIG_DEFERRED,
         "Deferred measurement: corrections as controlled gates "
         "(open circle = control on 0)"),
    ]
    print("\n=== Task 2: circuit diagrams ===")
    for qc, filename, title in circuits:
        print(title)
        print(qc.draw(output="text", fold=-1))        # also show in terminal
        # Draw with matplotlib; fold=-1 keeps the whole circuit on one row.
        # No title in the file: the report caption says what it shows.
        fig = qc.draw(output="mpl", fold=-1)
        fig.savefig(filename, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {filename}")


def predictions():
    """Task 1: hand predictions, typed in as numbers."""
    return {
        # every outcome m0m1 has probability 1/4
        "p_outcome": {m: 0.25 for m in OUTCOMES},
        # Bob's state before correction, as an operator acting on |psi>:
        # 00 -> Z|psi>, 01 -> ZX|psi>, 10 -> |psi>, 11 -> -X|psi>
        "bob_before": {"00": "Z", "01": "ZX", "10": "I", "11": "-X"},
        # correction (power of X, then power of Z) = (m1, 1 - m0)
        "correction": {"00": (0, 1), "01": (1, 1), "10": (0, 0), "11": (1, 0)},
        "Z": 0.5,                    # <Z> = cos(theta) = cos(pi/3)
        "X": -np.sqrt(3) / 4,        # <X> = sin(theta)cos(phi) = -0.4330
        "fidelity": 1.0,             # ideal protocol: check bit always 0
    }


def exact_check():
    """Task 2: Statevector check in textbook order."""
    pred = predictions()
    psi = psi_state().data
    paulis = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
              "Z": np.array([[1, 0], [0, -1]])}

    print("\n=== Task 2: exact check (Statevector) ===")

    # (a) The state just before Alice measures, grouped by her outcome.
    # reverse_qargs() puts the amplitudes in textbook order, so the index
    # of |q0 q1 q2> is 4*q0 + 2*q1 + q2; branch m0m1 = k is indices 2k, 2k+1.
    pre = QuantumCircuit(3)
    add_protocol_gates(pre)
    amps = Statevector(pre).reverse_qargs().data
    print("(a) state before Alice measures, branch by branch")
    for k, m in enumerate(OUTCOMES):
        branch = amps[2 * k: 2 * k + 2]
        prob = float(np.sum(np.abs(branch) ** 2))
        bob = branch / np.sqrt(prob)               # Bob's normalised state

        # Bob's state predicted in Task 1 (e.g. "ZX" means Z X |psi>).
        name = pred["bob_before"][m]
        op = np.eye(2)
        for ch in name.lstrip("-"):
            op = op @ paulis[ch]
        sign = -1 if name.startswith("-") else 1
        predicted = sign * op @ psi

        # Apply the Task 1 correction: X^a first, then Z^b.
        a, b = pred["correction"][m]
        fixed = (np.linalg.matrix_power(paulis["Z"], b)
                 @ np.linalg.matrix_power(paulis["X"], a) @ bob)

        # |<u|v>|^2 = 1 means equal up to a global phase.
        print(f"  {m}: P = {prob:.4f}  Bob = [{bob[0]:.4f}, {bob[1]:.4f}]  "
              f"overlap with {name}|psi> = {abs(np.vdot(predicted, bob))**2:.6f}  "
              f"after X^{a} Z^{b}: overlap with |psi> = "
              f"{abs(np.vdot(psi, fixed))**2:.6f}")

    # (b) Deferred-measurement circuit: whole protocol, no measurements.
    deferred = build_circuit(measure=False)
    sv = Statevector(deferred)

    # Outcome probabilities of m0 m1 from the Statevector. reverse_qargs()
    # makes the keys textbook order (qubit 0 leftmost); then keep bits 0, 1.
    probs = hp.marginal(sv.reverse_qargs().probabilities_dict(), [0, 1])
    print("(b) deferred-measurement circuit")
    for m in OUTCOMES:
        print(f"  P(m0m1 = {m}) = {probs.get(m, 0):.6f}  "
              f"(predicted {pred['p_outcome'][m]:.4f})")

    # Bob's qubit: trace out qubits 0 and 1, then compare with |psi>.
    # These calls pick qubits by index (qubit 2 = Bob), so no bit string
    # is reported here and no reordering is needed.
    rho_bob = partial_trace(sv, [0, 1])
    fid = state_fidelity(rho_bob, psi_state())
    purity = float(np.real(np.trace(rho_bob.data @ rho_bob.data)))
    z_bob = float(np.real(sv.expectation_value(Pauli("Z"), [2])))
    x_bob = float(np.real(sv.expectation_value(Pauli("X"), [2])))
    print(f"  Bob: fidelity with |psi> = {fid:.12f}, purity = {purity:.12f}")
    print(f"  Bob: <Z> = {z_bob:+.6f} (predicted {pred['Z']:+.4f}), "
          f"<X> = {x_bob:+.6f} (predicted {pred['X']:+.4f})")

    # Whole final state, as in Simulation 4.4 of the notes. With |Phi+> the
    # notes find |+>|+>|psi>. With |Phi-> the corrected branches carry the
    # signs +, -, +, - (for m0m1 = 00, 01, 10, 11), so Alice's qubits end
    # in (|00> - |01> + |10> - |11>)/2 = |+>|->. Textbook order throughout.
    plus = np.array([1, 1]) / np.sqrt(2)
    minus = np.array([1, -1]) / np.sqrt(2)
    want = np.kron(np.kron(plus, minus), psi)
    overlap = abs(np.vdot(want, sv.reverse_qargs().data)) ** 2
    print(f"  final state: |<+ - psi|out>|^2 = {overlap:.12f}")
    return {"probs": probs, "fidelity": fid, "Z": z_bob, "X": x_bob}


def sampled_run():
    """Task 3: run with SHOTS and SEED; estimates and SEs."""
    pred = predictions()
    print("\n=== Task 3: sampled runs ===")

    # The three runs, in the required order, each with its own seed.
    counts = {}
    for basis in ["Z", "X", "check"]:
        qc = build_circuit(measure=True, bob_basis=basis)
        counts[basis] = hp.run_counts(qc, SHOTS, SEED_RUNS[basis])
        print(f"run ({basis}), seed {SEED_RUNS[basis]}: counts "
              f"(m0 m1 bob) = {counts[basis]}")

    # Four frequencies of m0m1, from each run. They are NOT pooled: for a
    # circuit with mid-circuit measurements Aer seeds shot k with seed + k,
    # so seeds s and s + 1 give almost the same shots (shifted by one) and
    # the three runs are not independent samples of Alice's outcomes.
    print("frequencies of m0m1")
    for basis, c in counts.items():
        print_frequencies(f"run ({basis})", c, pred["p_outcome"])

    # Bob's <Z> and <X>: each shot gives +1 for bit 0 and -1 for bit 1.
    # SE = sqrt((1 - E^2)/N) with the PREDICTED E.
    print("Bob's expectation values")
    results = {}
    for basis in ["Z", "X"]:
        e, n = hp.expectation_from_counts(counts[basis], [2])
        se = hp.se_expectation(pred[basis], n)
        results[basis] = (e, se)
        report(f"<{basis}>", e, pred[basis], se, n)

    # Fraction of check outcomes 0 (estimate of the fidelity). The
    # prediction is exactly 1, so the predicted SE is 0 (see report()).
    print("check-bit run")
    f, n = check_fraction(counts["check"])
    se = hp.se_probability(pred["fidelity"], n)
    results["check"] = (f, se)
    report("fraction of check outcomes 0", f, pred["fidelity"], se, n)
    return results


def error_against_shots():
    """Task 3: N = 100, 1000, 10000; save a plot."""
    exact = predictions()["Z"]
    shots_list = [100, 1000, 10000]
    qc = build_circuit(measure=True, bob_basis="Z")

    print("\n=== Task 3: error of Bob's <Z> against N ===")
    errors, ses = [], []
    for i, n_shots in enumerate(shots_list):
        seed = SEED_SHOTS + i
        e, n = hp.expectation_from_counts(hp.run_counts(qc, n_shots, seed), [2])
        se = hp.se_expectation(exact, n)          # SE from the predicted E
        errors.append(abs(e - exact))
        ses.append(se)
        print(f"N = {n_shots:5d} (seed {seed}), |error| = {abs(e - exact):.4f}:")
        report("<Z>", e, exact, se, n)

    # Plot |error| with the predicted standard error sqrt((1 - <Z>^2)/N).
    n_line = np.logspace(np.log10(80), np.log10(12500), 200)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.loglog(n_line, np.sqrt((1 - exact ** 2) / n_line), color="0.55",
              lw=1.5, ls="--", label=r"predicted SE $\sqrt{(1-\langle Z\rangle^2)/N}$")
    ax.loglog(shots_list, errors, "o", color="#257de0", ms=8,
              label=r"|estimate $-$ exact|")
    ax.set_xlabel("shots N")
    ax.set_ylabel(r"error in Bob's $\langle Z\rangle$")
    ax.set_title(r"Bob's $\langle Z\rangle$: error against shots")
    ax.grid(True, which="both", color="0.9", lw=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_SHOTS, dpi=200)
    plt.close(fig)
    print(f"saved {FIG_SHOTS}")
    return {"N": shots_list, "error": errors, "se": ses}


def noise_study():
    """Task 4: rates 0, P_ERR/2, P_ERR, 2*P_ERR; save a plot."""
    rates = [0.0, P_ERR / 2, P_ERR, 2 * P_ERR]
    qc = build_circuit(measure=True, bob_basis="check")   # run (iii)

    print("\n=== Task 4: fidelity (check outcome 0) against error rate ===")
    fids, ses, exacts = [], [], []
    for i, p in enumerate(rates):
        seed = SEED_NOISE + i
        f, n = check_fraction(hp.run_counts(qc, SHOTS, seed, p=p))
        f_exact = exact_fidelity(p)               # prediction at this rate
        se = hp.se_probability(f_exact, n)        # SE from the predicted F
        fids.append(f)
        ses.append(se)
        exacts.append(f_exact)
        print(f"p = {p:.3f} (seed {seed}), exact F = {f_exact:.4f}, "
              f"loss 1 - F = {1 - f_exact:.4f}:")
        report("F", f, f_exact, se, n)

    # Plot: exact F(p) as a line, sampled F with one-SE error bars.
    p_line = np.linspace(0, rates[-1], 21)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(p_line, [exact_fidelity(p) for p in p_line], color="0.55",
            lw=1.5, ls="--", label="exact (density matrix)")
    ax.errorbar(rates, fids, yerr=ses, fmt="o", color="#257de0", ms=8,
                capsize=4, label=f"sampled, N = {SHOTS} per point")
    ax.set_xticks(rates)
    ax.set_xticklabels(["0", "p/2", "p", "2p"])
    ax.set_xlabel(f"depolarising error rate (p = {P_ERR})")
    ax.set_ylabel("fidelity F (fraction of check outcomes 0)")
    ax.set_title("Teleportation fidelity against gate noise")
    ax.grid(True, color="0.9", lw=0.6)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_NOISE, dpi=200)
    plt.close(fig)
    print(f"saved {FIG_NOISE}")
    return {"rates": rates, "fidelity": fids, "se": ses, "exact": exacts}


def main():
    hp.print_environment(seed=SEED)
    print(f"Matplotlib  {matplotlib.__version__}")   # not printed by helper
    print(f"pylatexenc  {metadata.version('pylatexenc')}")  # circuit drawings
    print("student", STUDENT_ID, "family", FAMILY, PARAMS)
    print(f"shots N = {SHOTS}, error rate p = {P_ERR}")
    print("bit order: textbook (qubit 0 leftmost); counts converted with "
          "to_textbook, state vectors with .reverse_qargs()")

    # Task 1: hand predictions (from the Task 1 write-up).
    pred = predictions()
    print("\n=== Task 1: predictions ===")
    print("P(m0m1) =", pred["p_outcome"])
    print("correction (power of X, power of Z) =", pred["correction"])
    print(f"<Z> = cos(theta) = {pred['Z']:+.4f}")
    print(f"<X> = sin(theta) cos(phi) = {pred['X']:+.4f}")

    # Task 2: the circuits (dynamic and deferred) and the exact check.
    draw_circuits()
    exact_check()

    # Task 3 and Task 4.
    sampled_run()
    error_against_shots()
    noise_study()


if __name__ == "__main__":
    main()
