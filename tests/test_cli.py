"""Tests for the REPL's follow-up detection, which gates BOTH source
reuse and (as of the history-contamination fix) whether prior turns are
fed to the model. A fresh standalone question must classify as NOT a
follow-up so no history bleeds into it; a referential turn must classify
as a follow-up so "explain it deeper" still works."""

from __future__ import annotations

from sift.cli import _is_followup


def test_fresh_standalone_questions_are_not_followups():
    # these must get NO conversation history -- the bug that poisoned the
    # API-server-watch answer with the prior kube-proxy iptables turn.
    for q in [
        "How does the API server handle a watch request?",
        "How does the scheduler score nodes for a pod?",
        "Where is the Bind function defined?",
        "What fields does the PodSpec struct have?",
    ]:
        assert _is_followup(q) is False, q


def test_referential_and_bare_continuations_are_followups():
    for q in [
        "explain it deeper",
        "what calls this?",
        "what language is it in?",
        "more",
        "elaborate",
        "explain",
    ]:
        assert _is_followup(q) is True, q


def test_empty_query_is_not_a_followup():
    assert _is_followup("") is False
    assert _is_followup("   ") is False
