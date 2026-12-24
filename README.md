# Spend It Right

A working, local Python web app for Live2.ai / EnCode 2027. Give a campaign brief and rupee budget, inspect the per-creator purchases and uncertainty, ask about a rejection, change the budget and approve the revised plan. The browser demonstration replays 11 June 2019. Approval is a local session decision. No payment service is connected.

## Run the project
Use Python 3.12 on Linux. Extract the source archive and open a terminal in the folder containing this README. The CPU wheel index is maintained by llama-cpp-python.
    
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements.txt
    python get_model.py
    python app.py

Open http://127.0.0.1:8080/ and click **Build plan**. Click a rejected candidate, try **Cut the budget to ₹6,00,000**, then click **Approve plan**. A revised budget clears approval. An infeasible brief or budget displays an error. The language model runs locally, needs about 469 MiB of disk space and requires no API key. No public deployment is configured. Sessions are temporary. The five supported subject families are gaming, technology, food, fitness and beauty. Review the extracted brief. The compact language model and title rules can miss context.

## Reproduce
After installing requirements, run **python reproduce.py**. From the downloadable source bundle this uses the supplied compact cohort. From the Git checkout it first reconstructs the data from the licensed, pinned public source (roughly 2 GB download). It then verifies the local Qwen weights, retrains the Intel model, runs the unit checks, replays five tuning dates and runs twenty anomaly trials. A Git-only checkout needs this step before app.py. Runtime and CPU costs depend on the machine. Inspect results/intel.json, results/tuning/five_dates.csv, audit_trials.csv, plans, and row-level tuning predictions. Historical windows overlap. No final-test result is reported.

## Agents and planner
- **Intel** trains a histogram gradient-boosting regressor on the log return relative to ten mature prior posts. A later training slice calibrates the 80% interval; followers are never model inputs.
- **Trend Scout** freezes 100 title keywords and fits a ridge forecast of four-week growth using weekly counts. Each origin refits only on available history.
- **Auditor** measures pairs of elevated results, abnormal posting gaps and recent title drift. Title rules match the brief and screen exclusions. An anomaly is an investigation signal, not an allegation about the creator.
- **Planner** maximizes a downside-aware integer objective (65% central estimate, 35% lower scenario), adjusted for momentum and audit risk. It applies the fixed rate card, funds four or more creators, caps million-subscriber creators at two, permits up to three posts per creator and enforces a 35% budget cap. Unallocated budget is allowed.
- **Language model** parses the brief, resolves a documented conflict (retain, penalize, hold), interprets follow-ups and selects evidenced answers. Numeric facts are rendered from planner/model data. The approval action transfers no funds. Prices, aliases and decisions can be inspected in plan JSONs.

## Evaluation and release
The Day 3 data note and roster are in DATA_NOTE.md and data/manifest.json. The team must share them through the organizer’s channel. Submit the frozen GitHub commit on Day 12 **before** running the final evaluation. From the clean, submitted checkout, run:

    python evaluate.py --submitted-freeze FULL_COMMIT_SHA

The software checks the local SHA and tracked working tree; the team must verify organizer receipt. The final evaluator has not been run on held-out outcomes. It measures later and unseen posts, repeats the unseen check with three prior posts, logs the prompts/responses for 100 seen and 100 unseen posts, and computes 95% intervals from 1,000 creator resamples. Then it computes trend, auditor, full-plan, baseline and ablation comparisons. Replace development figures in the PDF with measured final figures after the freeze. The live prototype, report and video still require delivery according to the organizer's instructions.

## Reporting and limitations
Views at collection are an allowed proxy for prior results under the single-snapshot rule. Organic historical totals do not identify causal ad lift, unique reach, purchases or audience demographics. Summed interval ends are planning scenarios; only post-level coverage was calibrated. Topic/avoid classifications and the cold-start evaluation have limitations. There is no assertion that every agent improves the outcome. The audit trials corrupt historical data only for controlled evaluation.

## Disclosure
OpenAI ChatGPT/Codex assisted with research, code, testing and writing. Data: YouNiverse by Manoel Horta Ribeiro and Robert West (CC BY 4.0). Models: project-trained scikit-learn HistGradientBoostingRegressor and Ridge; Qwen/Qwen2.5-0.5B-Instruct-GGUF, Q4_K_M, Apache 2.0, revision 9217f5db79a29953eb74d5343926648285ec7e67. CPython, pandas, NumPy, SciPy/HiGHS, PyArrow, joblib, llama-cpp-python/llama.cpp, HTML/CSS/JavaScript. Report and demo production used ReportLab, Playwright/Chromium and FFmpeg/Flite. Review this work as a team before presenting.

## Publishing the verified development snapshot
The downloadable source ZIP includes publish/Made.bundle, a portable Git repository for this development version. It excludes raw post-level data and local language-model weights. To publish using a GitHub login that has write access, run the following from the extracted project folder. The push is a normal fast-forward push; it will stop if the remote has incompatible changes.

    git clone publish/Made.bundle Made-publish
    cd Made-publish
    git remote set-url origin https://github.com/tusharmaviii26/Made.git
    git push -u origin main

The development commit is not the organizer's Day 12 submission. The staging ZIP contains the development PDF and the team-supplied repository URL. It still needs the final report after the official freeze and a working repository for judges.
