"""spire.design_db.verify_lean.lean_errors: a rejected proof's message shows Lean's errors, first ones first, and leaves
out the warnings. The gate used to keep the log's last 2 000 characters; the warnings of a proof copied from the
starting point filled them, and the first errors (the counterexamples) never reached the agent. Needs no lake: runs
in CI."""
from __future__ import annotations

from spire.design_db.verify_lean import lean_errors

WARNING = ("warning: GoldenCircuitProof.lean:{n}:21: This simp argument is unused:\n  and_false\n\n"
           "Hint: Omit it from the simp argument list.\n  [apply] simp only [h3, if_false] at htj hti hst\n\n"
           "Note: This linter can be disabled with `set_option linter.unusedSimpArgs false`\n")

LOG = ("lake build failed in /tmp/ws (exit 1):\n"
       "⚠ [7/8] Replayed GoldenCircuitProof\n"
       + "".join(WARNING.format(n=n) for n in range(40)) +
       "✖ [8/8] Building D0123456789_Proof (294s)\n"
       "trace: .> LEAN_PATH=/tmp/ws/.lake/build/lib/lean lean D0123456789_Proof.lean\n"
       "error: D0123456789_Proof.lean:111:101: The prover found a potentially spurious counterexample:\n"
       "Consider the following assignment:\ns.state = 2#3\n"
       + "".join(WARNING.format(n=n) for n in range(500, 520)) +             # warnings between the errors
       "error: D0123456789_Proof.lean:830:8: (kernel) unknown constant 'D0123456789_AC.issue_next'\n"
       "error: Lean exited with code 1\n"
       "Some required targets logged failures:\n- D0123456789_Proof\n"
       "error: build failed\n")


def test_errors_come_first_and_warnings_are_left_out():
    msg = lean_errors(LOG)
    assert msg.splitlines()[0] == "lake build failed in /tmp/ws (exit 1):"                  # the caller's header
    assert msg.splitlines()[1].startswith("error: D0123456789_Proof.lean:111:101: The prover found")
    assert "s.state = 2#3" in msg                                       # a message's own lines stay with it
    assert msg.index("111:101") < msg.index("830:8") < msg.index("error: build failed")   # in the log's order
    assert "warning" not in msg and "Hint" not in msg and "trace" not in msg and "Replayed" not in msg
    assert len(LOG) > 2000 and "111:101" not in LOG[-2000:]              # what the old tail lost


def test_plain_lean_messages_and_the_limits():
    log = "".join(f"F.lean:{n}:0: error: unknown identifier 'x{n}'\n{'y' * 50}\n" for n in range(100))
    msg = lean_errors("a proof does not establish its spec statement:\n" + WARNING.format(n=1) + log, limit=700)
    assert msg.startswith("a proof does not establish its spec statement:\nF.lean:0:0: error: unknown identifier")
    assert msg.endswith("more error messages left out") and len(msg) < 1000
    assert lean_errors("error: " + "z" * 5000, each=100).endswith("z …")                  # one long message, cut


def test_a_log_without_errors_keeps_its_tail():
    log = "no proof given\n" + "x" * 3000
    assert lean_errors(log) == log[-2000:]
