"""Data for the /papers page: the papers the test-writing work (Part 2) uses, grouped by
role. Titles and first authors checked against the arXiv pages (2026-12-11)
or the thesis bibliography; left empty where not checked."""

from __future__ import annotations

# The two systems of the final evaluation, with how each was used.
COMPARED = [
    {"name": "ReProAgent",
     "title": "ReProAgent: Tool-Augmented Multi-Stage Agentic Generation of Bug Reproduction Tests from Issue Reports",
     "authors": "Quanjun Zhang et al.", "year": 2026, "where": "arXiv 2607.09123",
     "url": "https://arxiv.org/abs/2607.09123",
     "what": "A pipeline of four agent stages: bug localization, root cause analysis, assertion-aware test "
             "planning, and test generation with a triadic review (three checks that the failure matches "
             "the issue). Tools: code search, a code knowledge graph, and running code in a Docker sandbox.",
     "reports": "58.4% of SWT-bench Lite (156 of 267) with GPT-5-mini; $0.14 per bug.",
     "used": "The main same-model baseline. We scored the tests it published with the official SWT-bench "
             "scorer (our verdicts match its own on 48 of 48 bugs) and quote its cost."},
    {"name": "Issue2Test",
     "title": "Issue2Test: Generating Reproducing Test Cases from Issue Reports",
     "authors": "Noor Nashid, Islem Bouzenia, Michael Pradel, Ali Mesbah", "year": 2025,
     "where": "arXiv 2503.16320", "url": "https://arxiv.org/abs/2503.16320",
     "what": "A fixed three-phase workflow: issue comprehension (root-cause hypotheses, project test "
             "guidelines, related files), test generation, and a refinement loop that runs the test and asks "
             "the LLM whether the failure matches the issue.",
     "reports": "30.4% of SWT-bench Lite (84 of 276) with GPT-4o-mini, scored by its own runner; 32.9% "
                "with Claude 3.5 Sonnet.",
     "used": "The second same-model baseline. It publishes no tests, so we ran its released code "
             "(commit ff947ae) with GPT-5-mini on 200 bugs and scored them officially. Its published "
             "GPT-4o-mini list is also on the leaderboard page."},
]

GROUPS = [
    ("Benchmark and scoring", [
        ("SWT-bench", "SWT-Bench: Testing and Validating Real-World Bug-Fixes with Code Agents",
         "Mündler et al.", "NeurIPS 2024", "https://arxiv.org/abs/2406.12952",
         "The benchmark and the official scorer used for every result here (SWT-bench Lite, 276 bugs)."),
        ("SWE-bench", "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?",
         "Jimenez et al.", "2023", "https://arxiv.org/abs/2310.06770",
         "The GitHub issues and Docker environments SWT-bench is built on."),
    ]),
    ("Ideas our architecture builds on", [
        ("MASAI", "MASAI: Modular Architecture for Software-engineering AI Agents", "Arora et al.", "2024",
         "https://arxiv.org/abs/2406.11638",
         "Sub-agents for issue resolution; our three scouts take their roles from it (Test Template "
         "Generator, Issue Reproducer, Edit Localizer), and it suggests different models per sub-agent."),
        ("LbMAS", "Exploring Advanced LLM Multi-Agent Systems Based on Blackboard Architecture", "Han et al.", "2025",
         "https://arxiv.org/abs/2507.01701", "The first blackboard-based LLM multi-agent system: agents share "
                                             "what they find on a common board."),
        ("Blackboard for data science", "LLM-based Multi-Agent Blackboard System for Information Discovery in "
         "Data Science", "Salemi et al.", "2025", "https://arxiv.org/abs/2510.01285",
         "Requests posted on a board, agents decide themselves whether to answer: the design closest to ours."),
        ("PatchBoard", "PatchBoard: Schema-Grounded State Mutation for Reliable and Auditable LLM Multi-Agent "
         "Collaboration", "Zhang et al.", "2026", "https://arxiv.org/abs/2605.29313",
         "A shared state of validated, structured entries instead of free dialogue; our board's fixed "
         "sections with required evidence follow the same idea."),
        ("MAST", "Why Do Multi-Agent LLM Systems Fail?", "Cemri et al.", "NeurIPS 2025",
         "https://arxiv.org/abs/2503.13657",
         "Gains of multi-agent systems over single agents are often small; agents ignoring each other's "
         "input is a common failure. The reason our board pushes findings to every agent."),
    ]),
    ("Other systems on the leaderboard", [
        ("e-Otter++", "Heterogeneous Prompting and Execution Feedback for SWE Issue Test Generation and "
         "Selection", "", "2025", "https://arxiv.org/abs/2508.06365", "Generates several tests and selects one."),
        ("Otter", "Otter: Generating Tests from Issues to Validate SWE Patches", "Ahmed et al.", "ICML 2025",
         "https://arxiv.org/abs/2502.05368", "Tests from issues before any fix exists."),
        ("AssertFlip", "AssertFlip: Reproducing Bugs via Inversion of LLM-Generated Passing Tests", "Khatib et al.", "2025", "https://arxiv.org/abs/2507.17542",
         "Writes a passing test, then inverts its assertion."),
        ("SWE-agent", "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering",
         "Yang et al.", "2024", "https://arxiv.org/abs/2405.15793", "General software agent; run on SWT-bench by its authors."),
        ("AutoCodeRover", "AutoCodeRover: Autonomous Program Improvement", "Zhang et al.", "2024",
         "https://arxiv.org/abs/2404.05427", "Program repair agent; run on SWT-bench by its authors."),
        ("LIBRO", "Large Language Models are Few-shot Testers: Exploring LLM-based General Bug Reproduction",
         "Kang et al.", "ICSE 2023", "https://arxiv.org/abs/2209.11515", "The first LLM bug reproduction from bug reports."),
        ("OpenHands", "OpenHands: An Open Platform for AI Software Developers as Generalist Agents",
         "Wang et al.", "2024", "https://arxiv.org/abs/2407.16741", "Its cost per bug is on the cost page (from ReProAgent's paper)."),
    ]),
    ("Bug reproduction tests, more broadly", [
        ("Agentic bug reproduction at Google", "Agentic Bug Reproduction for Effective Automated Program "
         "Repair at Google", "Cheng et al.", "2025", "https://arxiv.org/abs/2502.01821",
         "Industrial agent that writes the reproduction test before repairing."),
        ("Failing BRT taxonomy", "A Taxonomy of Failing Bug Reproduction Tests on SWT-Bench", "", "2026",
         "https://arxiv.org/abs/2611.13395", "Why generated reproduction tests fail."),
        ("Cognitive layered evaluation", "Test Case Generation from Bug Reports via Large Language Models: A "
         "Cognitive Layered Evaluation Framework", "Qureshi and Jiang", "2025",
         "https://arxiv.org/abs/2510.05365", "How well LLMs understand bug reports when writing tests."),
    ]),
]

NO_PAPER = ["Aider (a coding tool)", "Amazon Q Developer Agent (a product)"]


def build() -> dict:
    return {"compared": COMPARED, "groups": GROUPS, "no_paper": NO_PAPER}
