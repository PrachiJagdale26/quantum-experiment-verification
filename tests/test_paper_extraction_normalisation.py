"""A model that lists references as plain strings must not make the whole paper analysis fall back to rules."""

import json

from src.llm.extractor import ProposalExtractor

TEXT = ("Meta-designing quantum experiments. Here we train a language model to write programs that generate "
        "families of quantum experiments. Our work is limited to discrete parameters. Future work will extend it "
        "to continuous parameters.")


class FakeLLM:
    demo_mode = False
    provider_name, model_name = "fake", "fake-1"
    last_call = {"provider": "fake", "model": "fake-1", "live": True}

    def is_configured(self):
        return True, "fake"

    def complete(self, *a, **kw):
        return json.dumps({
            "title": "Meta-designing quantum experiments",
            "research_problem": "Finding general design concepts for quantum experiments.",
            "research_objective": "Train a language model to write experiment-generating programs.",
            "methodology": "Language model trained on generated experiment families.",
            "limitations": ["Limited to discrete parameters."],
            "future_work": ["Extend to continuous parameters."],
            "evidence_and_citations": ["Vaswani, A. et al. NeurIPS (2017).", {"reference": "Krenn, M. (2020)"}],
        })


def test_string_citations_are_kept_and_the_model_analysis_survives():
    p = ProposalExtractor(FakeLLM()).extract_research_paper(TEXT, document_title="Meta-designing")
    assert p.limitations == ["Limited to discrete parameters."]          # model output kept, not the rule fallback
    assert p.future_work == ["Extend to continuous parameters."]
    assert p.evidence_and_citations[0] == {"reference": "Vaswani, A. et al. NeurIPS (2017).",
                                           "source": "model output (not verified)"}
    assert p.evidence_and_citations[1] == {"reference": "Krenn, M. (2020)"}
