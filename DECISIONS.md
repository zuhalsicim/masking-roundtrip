# Decisions

Each entry: what was chosen, why, and what was rejected.

## Masking, coreference, and round-trip measurement

### Union-safe span merging and line-break NER splitting

When rules and spaCy NER detect overlapping spans (for instance a street address containing a city name), `maskrt/spans.py` merges overlapping intervals into their character union so no boundary character can leak between partial spans, assigning the label of the higher-priority detector (`rules` before `ner`) and breaking ties by length. Conversely, small NER models occasionally join two list items across a newline into one `PERSON` span; `split_at_newlines` (`maskrt/ner.py`) splits every NER span at `\n` before merging so two distinct people on adjacent lines never share one placeholder. Rejected: non-maximum suppression that drops overlapping spans, or trusting raw multi-line spaCy entity boundaries.

### Unambiguous token-subset person linking and longest-mention restoration

Within a document, `"Martin Koch"` followed by `"Herr Koch"` refers to the same person and must receive the same `[PERSON_1]` placeholder so the language model can follow who did what, whereas `"Anna"` after both `"Anna Lehmann"` and `"Anna Petersen"` is ambiguous. `_Numbering._link_person` (`maskrt/masking.py`) strips honorific titles (`Herr`, `Frau`, `Dr.`, `Mr.`, `Ms.`) and links a new `PERSON` span to an earlier placeholder if and only if *exactly one* earlier person has name tokens that are a subset or superset of the new tokens; on unmasking, the longest surface mention (`"Martin Koch"`) is restored. Both split errors (one labelled person assigned multiple placeholders) and merge errors (distinct people assigned the same placeholder) are measured in `maskrt/metrics.py`. Rejected: exact string matching alone, which splits every surname reference, or greedy last-mention linking, which silently merges family members or colleagues who share a name.

### Grammar-tolerant unmasking without corrupting prose or invented tokens

Small instruction models (`Qwen2.5-1.5B-Instruct` at `Q4_K_M`) frequently alter placeholders in summaries (`[Person 1]`, `(PERSON_1)`, `PERSON_1`, `[CUSTOMER ID_1]`, or German/English type translations like `[KUNDENNUMMER_1]`), and occasionally hallucinate unsent indices (`[PERSON_3]`). `find_placeholders` (`maskrt/masking.py`) maps German and English type aliases back to canonical types and requires either a bracket delimiter or an underscore so ordinary prose (`"Person 1 in the table"`) is never rewritten, while `unmask_robust` leaves any placeholder absent from the caller's per-document `mapping` untouched rather than deleting it silently. Rejected: blind case-insensitive regex replacement without delimiter guards, or stripping unrecognized brackets and hiding model hallucinations.

### Non-space character leakage scoring and synthetic-only PII corpus

A labelled PII span counts as *protected* (`span_protected` in `maskrt/metrics.py`) only when *every* non-whitespace character of the span falls inside a masked interval; masking `"Martin"` while leaving `"Koch"` unmasked counts as a leak (`recall = 1 - leak_rate`). All `data/` documents are synthetic German and English messages verified by tests (`tests/test_rules_and_data.py`) to use exclusively RFC 2606 reserved email domains (`.example`, `example.com/.org/.net`) and invalid ISO 13616 IBAN checksums, locked by `data/MANIFEST.sha256`. Rejected: token-overlap F1 that gives partial credit for half-leaked phone numbers or names, or testing on scraped real personal data.

### Active guard entrypoint, spaCy package fallback, and digit-free NER guard filter

`maskrt/guard.py` (`MaskingGuard` and `redact`) and the standalone `drawerrr_adapter.py` expose the masking pipeline directly as an outbound PII redaction and round-trip guard (`python -m maskrt guard` and `drawerrr-eval-core` `--adapter drawerrr_adapter.py`). `maskrt/ner.py` checks `models/spacy/<name>-3.8.0` first for offline reproducibility and otherwise falls back to standard installed spaCy packages (`python -m spacy download ...`), failing with the exact download command when a requested model is absent. In `MaskingGuard`, `mode="auto"` prefers the faster, higher-precision language models (`de_core_news_sm`, `en_core_web_sm`) before `xx_ent_wiki_sm` and degrades to rules-only if no spaCy model is installed, and drops NER `PERSON`/`LOCATION` hits containing digits so small models do not corrupt version tags, hex colors, or short hashes. Rejected: requiring manual tarball unpacking when standard spaCy model wheels are installed, or loading all three spaCy pipelines unconditionally per subprocess invocation.

## Checks and CI

### pre-commit runs the checks

One file, `.pre-commit-config.yaml`, lists every check with a pinned version. The same hooks run locally before each commit and in CI on every push (job `pre-commit` in `.github/workflows/ci.yml`), so a check cannot pass in one place and fail in the other. Rejected: a Makefile or a script, which runs only when someone remembers it, and pre-commit.ci, which needs a GitHub App with write access to the repository.

### Basic file checks (pre-commit-hooks)

`check-yaml` and `check-toml` stop config files that would not parse, `check-merge-conflict` stops leftover conflict markers, `check-added-large-files` stops a file over 500 kB from being committed by accident, and two fixers remove trailing spaces and add the final newline, so diffs show only real changes. No hook touches `data/` and `results/`: those files are written by code and must stay byte for byte as it wrote them.

### ruff check and ruff format

One fast tool for lint, import order and formatting. CI used to run only `ruff check`; the hook also runs `ruff format`, which reformatted eight files once. Only the layout changed: the syntax tree of every file is the same as before, except that one docstring in `maskrt/masking.py`, which opens with a quotation mark, now starts with a space. Rejected: flake8, isort and black, three tools for what ruff does alone.

### Strict static typing, dead-code detection, and module boundaries

`mypy --strict` (`2.4.1`) checks `maskrt/` and `tests/` (`maskrt/py.typed` marks the package as typed, alongside `tsc --noEmit` in `web/`). `vulture` (`2.16`) flags unused functions and variables, and `import-linter` (`2.17`) enforces a five-layer architecture (`__main__ -> pipeline | report -> survival | metrics | llm -> masking | ner | rules | dataset -> spans`) plus mutual independence of `maskrt.masking`, `maskrt.ner`, `maskrt.rules`, and `maskrt.dataset`. Rejected: leaving Python untyped while only the TypeScript viewer was type-checked, or letting regex rules, spaCy wrappers, and placeholder logic depend on one another.

### typos

Finds misspelled words in code, comments and the README. It knows a list of common misspellings and flags nothing else, so most names and units pass. It only reports, never fixes: its automatic fix once corrupted German words in this repository's code, and it would do the same to any name that looks like a misspelling. `pyproject.toml` lets through the German summary of the README and the German words the rules match (month names, street words such as `feld`, `ADRESSE`). Rejected: codespell, which does the same with a longer list of exceptions to keep.

### actionlint

Checks the workflow files before they are pushed: syntax, `${{ }}` expressions, the inputs of known actions, and every `run:` script through ShellCheck where ShellCheck is installed (as on GitHub's runners). Rejected: finding these errors only when a run fails.

### zizmor

Security checks for the workflows: actions not pinned to a commit, the checkout token left in the workspace, permissions wider than needed, values from outside pasted into shell commands. Rejected: reviewing workflows by eye only; zizmor knows the attacks that have hit real projects and runs on every change.

### gitleaks

Stops a commit that contains a key, a token or a password. Before a commit it reads what is staged; in CI, where nothing is staged, the step "No secret in any commit" reads the whole history (hence `fetch-depth: 0`). GitHub's secret scanning and push protection are on as well, but they act only when a commit reaches GitHub; gitleaks stops it before it leaves the machine. Rejected: the gitleaks GitHub Action, a second copy of the same tool with a version of its own to keep up to date.

### Coverage in the run summary

The tests run under coverage.py (`coverage run -m pytest`, with branch coverage), and `coverage report --format=markdown` writes the table into the run summary, so every run shows what the tests reach. Coverage counts the package `maskrt/`; the steps that need the language model (`llm.py`, `pipeline.py`) cannot run in CI, and the smoke step runs the command line. The floor `fail_under = 60` in `pyproject.toml` fails the run when coverage drops. Rejected: Codecov, a third-party app with a token; coverage comments on pull requests, which need a bot with write access; pytest-cov, a plugin for what one more command does.

### pip-audit

`.github/workflows/pip-audit.yml` installs the packages the way CI installs them for the tests and checks every installed package, the dependencies of the dependencies included, against the Python advisory database: on pushes to `main` and every Monday, because new advisories appear without any change here. Rejected: Dependabot alerts alone, which see only the packages named in the requirement files, and `pypa/gh-action-pip-audit`, a wrapper around the same tool whose last release is from August 2024.

### Actions pinned to commit SHAs

A tag such as `v7` can be moved to other code; a commit SHA cannot. The version stays as a comment, and Dependabot updates both. Every checkout sets `persist-credentials: false`, because no job pushes, and the token of every job may only read the repository (`contents: read`); only the CodeQL job may also write its findings (`security-events: write`). Rejected: tags, which trust the action's owner and everyone who can push to it.

### Dependabot

Once a week, one grouped pull request per ecosystem: GitHub Actions, the pre-commit hooks and pip (`requirements*.txt`) and npm (`web/`). A release is proposed only when it is seven days old, so a broken or hijacked release is usually withdrawn before it gets here. `requirements.txt` holds the versions the published run used (spaCy). Its pull requests are never merged automatically: a bump to one of these pins needs a new run first, and is merged together with that run's results or closed. Rejected: Renovate, which needs an app, and updating by hand, which does not happen.

### CodeQL

GitHub's code scanning for the Python code: injection, path traversal, unsafe deserialisation, weak cryptography. It runs on pushes to `main` and on pull requests, and its findings appear under Security > Code scanning. Rejected: Bandit, which looks at one statement at a time, while CodeQL follows a value from where it enters to where it is used.

### CONTRIBUTING.md

The contributor guide (setup, checks, layout, rules for every change) is `CONTRIBUTING.md`, the file GitHub links when someone opens an issue or a pull request. Rejected: rules spread over the README, where nobody looks for them before a change.
