# Engineering Roadmap

| Phase | Title | Outcome |
|---|---|---|
| DATHEON-MLDS-00 | Repository and Engineering Foundation | Public repo, structure, Conda environment (datheon-ml via environment.yml), Anaconda Navigator/JupyterLab setup, CI, docs |
| DATHEON-MLDS-01 | Multi-Class Classification | Task 01 notebook + src + tests, verified |
| DATHEON-MLDS-02 | Housing Price Prediction | Task 02 notebook + src + tests, verified |
| DATHEON-MLDS-03 | Customer Churn Prediction | Task 03 notebook + src + tests, verified |
| DATHEON-MLDS-04 | NLP Sentiment Classification | Task 04 notebook + src + tests, verified |
| DATHEON-MLDS-05 | Final Verification and Submission Preparation | Full re-run, audit, checklist sign-off |

Environment note (DATHEON-MLDS-00-R02): the project uses Conda as the
primary environment manager. The dedicated `datheon-ml` environment is
defined by the exact specification in `environment.yml`; Anaconda
Navigator + JupyterLab (kernel `datheon-ml`) are the preferred
interactive notebook tools. The Conda `base` environment is never
modified.

## Dates

- **Official submission deadline: 11 January 2027.**
- **Target completion: 10 January 2027** (one buffer day before the
  deadline, so submission is never left to the last hour).

## Submission policy notes

- The internship permits submission of two or three completed tasks
  according to the dashboard wording, but our implementation target is
  **all four tasks**.
- The submitted repository link can be edited or resubmitted only
  within **24 hours** of submission; after that it is permanently
  locked. Phase 05 must therefore finish with a full verification pass
  (see submission-checklist.md) before anything is submitted.
- Nothing is submitted to Datheon, and no certification is claimed,
  without explicit authorization from the repository owner.

## Phase gates

Each phase ends with: relevant checks run (Ruff, tests, notebook
execution where applicable), progress.md updated with verified results
only, a conventional commit, and a push. No phase starts the next
task's implementation early.