---
title: Overlap
emoji: ⚛️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
short_description: LLM research-gap finder and experiment planner for quantum physics
---

# Overlap

An AI research assistant for quantum physics. It finds research gaps in the literature, checks whether
they are really new, drafts an experiment plan for a researcher to approve, and verifies the plan in a
Qiskit simulation, with evidence for every claim.

- **AI drafts:** Google Gemini reads papers and writes gaps and plans.
- **Code checks:** every quote is searched in the paper, novelty is decided by database searches and
  fixed rules, and Qiskit runs the circuit.
- **You decide:** the researcher chooses the gap and approves the plan.

The demo starts with a prepared corpus of quantum papers on entanglement and decoherence. Work done in
the Space is not kept after it restarts.

Source code: https://github.com/PrachiJagdale26/quantum-experiment-verification

Team: Prachi Jagdale, Dhyeykumar Patel, Balaji Mali.
