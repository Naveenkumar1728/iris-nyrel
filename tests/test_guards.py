"""Two standing guards (2026-10-01). No model.

**Q3 — the comparator never decides convergence.** Convergence is the QC-delta rule and nothing
else (§10; §18 rejects model output as a convergence condition). Asserted three ways: the check
takes a state-change magnitude, the log and `k`; nothing in the convergence path names a
comparator or a likelihood; and a run whose reasoner reports wildly different likelihoods for
the same words converges on exactly the same pass with exactly the same deltas.

**The QC delta reaches her only as feeling, never as a number or a series.** Every string the
model is given — to continue from, or to read a reaction off — is, verbatim, something the lead
said or something in her memory, and none carries a number the QC layer produced.
"""

import ast
import inspect
import pathlib
import re
import textwrap

import numpy as np

from nyrel.llm.confidence import GenerationTrace
from nyrel.llm.turns import TurnReasoner
from nyrel.qc import convergence
from nyrel.qc.convergence import check_convergence, raw_resting_baseline, resting_baseline
from nyrel.runtime.machine import State
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import Reasoned, StubReasoner

REPO = pathlib.Path(__file__).resolve().parent.parent
FORBIDDEN = ("comparator", "likelihood", "logprob", "familiar", "recogni", "trace")


# ── Q3 ──────────────────────────────────────────────────────────────────────

def test_the_convergence_check_takes_a_magnitude_the_log_and_k():
    assert list(inspect.signature(check_convergence).parameters) == [
        "raw_magnitude", "log", "k", "window", "content_moved"]


def identifiers(source):
    tree = ast.parse(textwrap.dedent(source))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
    return {name.lower() for name in names}


def test_nothing_in_the_convergence_path_names_a_comparator_or_a_likelihood():
    sources = [
        inspect.getsource(convergence),
        inspect.getsource(Orchestrator.run_genesis),
        inspect.getsource(Orchestrator.escalate_silence),
        inspect.getsource(Orchestrator._close_turn),
    ]
    for source in sources:
        for name in identifiers(source):
            assert not any(word in name for word in FORBIDDEN), f"{name!r} in a convergence path"


class Likelihood(StubReasoner):
    """The stub, reporting a chosen per-token likelihood for everything it thinks — the
    quantity a comparator would be built from."""

    def __init__(self, logprob, **kwargs):
        super().__init__(**kwargs)
        self._logprob = logprob

    def think(self, memory, coordinate):
        reasoned = super().think(memory, coordinate)
        tokens = tuple(reasoned.text.split())
        return Reasoned(text=reasoned.text, trace=GenerationTrace(
            reply=reasoned.text, tokens=tokens,
            logprob_chosen=tuple(self._logprob for _ in tokens),
            entropy_nats=tuple(-self._logprob for _ in tokens)))


def test_how_likely_her_own_words_are_changes_nothing_about_convergence():
    runs = []
    for logprob in (-0.01, -4.2, -11.7):
        orchestrator = Orchestrator(reasoner=Likelihood(logprob, settling=0.6),
                                    rng=np.random.default_rng(6))
        outcome = orchestrator.run_genesis(max_iterations=20)
        runs.append((outcome, [tuple(e.raw) for e in orchestrator.log.entries],
                     [item.content for item in orchestrator.substrate.items]))
    assert runs[0][0].converged
    assert runs[0] == runs[1] == runs[2]


# ── Phase 3 candidates are not production ───────────────────────────────────

def test_nothing_in_production_reads_a_candidate_vector():
    """The suppression, curiosity and recognition vectors are CANDIDATES (2026-10-01): extracted
    and measured, not wired. Nothing in the package or the entry point may name them, their
    directory, or the harness that applies them."""
    for root in (REPO / "nyrel", REPO / "app"):
        for path in root.rglob("*.py"):
            if "_kokoro" in path.parts:
                continue
            source = path.read_text(encoding="utf-8")
            for word in ("vectors/candidates", "vectors\\candidates", "cand_", "p3_harness",
                         "suppression"):
                assert word not in source, f"{path} refers to {word!r}"


# ── the QC-delta guard ──────────────────────────────────────────────────────

WORDS = ["amber", "birch", "cedar", "dune", "ember", "fern", "glade", "heath", "inlet",
         "juniper", "kelp", "larch", "moss", "nettle", "osier", "pine", "quartz", "reed"]


class Recording:
    """A steering, reading backend double that keeps every string it is handed. Its replies
    are digit-free words, so any digit that reaches it was put there by the system."""

    steers = True
    reads = True

    def __init__(self):
        self.received: list[str] = []
        self._calls = 0

    def generate_turns(self, turns, temperature, coordinate=None):
        self.received.extend(text for _, text in turns)
        self._calls += 1
        return " ".join(WORDS[(self._calls + offset) % len(WORDS)] for offset in range(5))

    def generate_stream(self, lines, temperature, coordinate=None):
        """A thought (B1, 2026-10-13): her own lines as one stream. Each line is kept as
        its own string, so the guards below check every line against her memory."""
        self.received.extend(lines)
        self._calls += 1
        return " ".join(WORDS[(self._calls + offset) % len(WORDS)] for offset in range(5))

    def read_reaction(self, text):
        self.received.append(text)
        return (0.21, -0.13, 0.08)


LEAD = ["the gate was left open again", "nobody mended the fence", "it rained on the washing"]


def lived():
    backend = Recording()
    orchestrator = Orchestrator(reasoner=TurnReasoner(backend), rng=np.random.default_rng(8))
    orchestrator.run_genesis(max_iterations=6)
    for sentence in LEAD:
        orchestrator.take_turn(sentence, 0.3)
    for _ in range(40):
        if orchestrator.escalate_silence():
            break
    if orchestrator.state is State.IDLE:
        for _ in range(3):
            orchestrator.idle_tick()
    return orchestrator, backend


def test_every_string_the_model_receives_is_the_leads_words_or_her_memory_verbatim():
    orchestrator, backend = lived()
    assert backend.received, "nothing reached the model, so nothing was tested"
    allowed = {item.content for item in orchestrator.substrate.items} | set(LEAD)
    for text in backend.received:
        assert text in allowed, f"the model was given a string that is neither: {text!r}"


def qc_numbers(orchestrator):
    """Every number the QC layer produced in this life, and what was derived from them."""
    numbers = []
    for entry in orchestrator.log.entries:
        numbers.append(entry.magnitude)
        numbers.append(float(np.linalg.norm(entry.raw)))
        numbers.extend(float(x) for x in entry.raw)
        if entry.self_referentiality_mean is not None:
            numbers.append(float(entry.self_referentiality_mean))
    numbers.extend(item.self_referentiality for item in orchestrator.substrate.items)   # weight = QC delta
    numbers.extend(item.self_reference for item in orchestrator.substrate.items
                   if item.self_reference is not None)
    numbers.append(resting_baseline(orchestrator.log))
    numbers.append(raw_resting_baseline(orchestrator.log))
    return [n for n in numbers if n != 0.0]


def test_no_number_derived_from_the_qc_delta_appears_in_any_string_the_model_receives():
    orchestrator, backend = lived()
    numbers = qc_numbers(orchestrator)
    assert len(numbers) > 100
    renderings = set()
    for number in numbers:
        renderings.add(repr(number))
        renderings.add(f"{number:g}")
        for places in range(1, 7):
            renderings.add(f"{number:.{places}f}")
    renderings = {r for r in renderings if len(r) >= 3}
    for text in backend.received:
        for rendering in renderings:
            assert rendering not in text, f"a QC number ({rendering}) reached the model in {text!r}"


def test_no_number_and_no_series_at_all_reaches_the_model():
    """The fixture's words carry no digit, so any digit in a prompt was put there by the system
    — a count, a delta, a pass number, a series."""
    _, backend = lived()
    for text in backend.received:
        assert not re.search(r"\d", text), f"a digit reached the model: {text!r}"
