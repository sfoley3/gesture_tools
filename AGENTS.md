<claude-mem-context>
# Memory Context

# [gesture_tools] recent context, 2026-08-12 5:36pm PDT

Legend: 🎯session 🔴bugfix 🟣feature 🔄refactor ✅change 🔵discovery ⚖️decision
Format: ID TIME TYPE TITLE
Fetch details: get_observations([IDs]) | Search: mem-search skill

Stats: 47 obs (19,930t read) | 498,949t work | 96% savings

### Aug 11, 2026
215 7:27a 🟣 Prompt Adult Holdout Training Mode Added to speech_inv
216 " ✅ Early Stopping and max_epochs Now Config-Controlled in train.py
217 " 🔵 Val vs. Test Set Gap in Adult-Only VTD Run
220 8:40a 🔴 eval.py: Holdout Manifest Fallback Prevents FileNotFoundError
221 " 🔵 speech_inv: Validation Set During Prompt Adult Holdout Training Is the Training Set
224 9:10a 🟣 speech_inv: Mixed PROMPT-Adult + Longitudinal Split Mode Implemented
225 " ⚖️ speech_inv: Mixed PROMPT+Longitudinal Experiment Design Rationale
227 9:21a 🔵 speech_inv: Full Model Architecture and Training Pipeline Confirmed
228 9:55a 🟣 dataset_diagnostics/timing_fps_audit.py: Standalone Timing and FPS Audit Tool Created
232 10:13a 🔵 speech_inv: Timing/FPS Audit Reveals Clean PROMPT Corpus, 3 Flagged Longitudinal Utterances
233 " 🟣 speech_inv: Speaker-Held-Out Audio Domain Classifier Diagnostic Added
237 4:17p ⚖️ ICASSP 2027 Child VTD Inversion: Paper Narrative Reframed Around Cross-Domain Generalization
238 4:19p ⚖️ speech_inv ICASSP 2027 Paper: Reframing Around Cross-Domain Generalization Challenges
240 4:20p 🔵 speech_inv Literature Survey: Related Work on Acoustic-to-Articulatory Inversion and Child Speech
242 5:30p ⚖️ speech_inv: Speaker Counts Clarified and Steps 1–7 Implementation Plan Requested
244 5:48p ⚖️ speech_inv: Full WavLM Base Training Manifest Design Requested
246 5:50p 🔵 speech_inv: Full Training Architecture Confirmed for Manifest Design
251 5:51p 🟣 speech_inv: ManifestVTDataset and fit_manifest Config Key Implemented
252 5:53p 🟣 speech_inv: vtd_corr.py Extended for Manifest-Driven Ground-Truth Resolution
255 5:54p 🟣 speech_inv: Full WavLM Crossing Manifest Builder Implemented
257 5:57p 🟣 speech_inv: run_fit_queue.py — Filesystem-Locked Multi-GPU Job Runner Implemented
258 " 🟣 speech_inv: collect_fit_results.py — Analysis-Ready CSV Aggregation from Completed Fits
259 " 🔴 speech_inv: vtd_corr.py --output_dir Argument Added; run_fit_queue.py Updated to Pass It
260 " 🔵 speech_inv: py_compile Fails on macOS Due to Python Cache Permission Denial
261 5:58p 🟣 speech_inv: Full Crossing Unit Test Passes — 183 Fits Verified with No Leakage
262 " 🟣 speech_inv: subject_id_map Added for Cross-Corpus Speaker Identity Resolution
269 6:00p 🔴 speech_inv: eval.py speaker/domain/age_group Batch Extraction Moved to VTD Loop
272 " 🔴 speech_inv: run_fit_queue.py KeyboardInterrupt Detection and Claim-Re-Entry Fixed
273 6:03p 🟣 speech_inv: Explicit Speaker Registry Added to Crossing Spec and Builder
274 " 🟣 speech_inv: collect_fit_results.py End-to-End Test Coverage Added
278 " 🟣 speech_inv: run_fit_queue.py Phase Markers Enable Partial-Fit Retry
283 6:04p ✅ speech_inv: wandb Added to requirements.txt
285 6:12p ⚖️ speech_inv: Simplified Child Training Strategy Proposed — Full Split + Adults Instead of LOSO
287 6:13p 🟣 speech_inv: PROMPT Child LOSO+Both-Adults Replaced with Registered-Split+Both-Adults (183→162 fits)
289 " 🔵 speech_inv: test_full_wavlm_crossing Passes — 162 Fits Verified Across 11 Experiment Types
291 " 🔵 speech_inv: All Core Modules Compile Clean and Suite Test Passes — Working Tree Clean
292 6:14p 🔵 speech_inv: Git Status vs origin/main — All Modified and Untracked Files Confirmed
294 " ✅ speech_inv: config_full_wavlm_base.json max_epochs Reduced from 100 to 50
295 6:31p 🔵 speech_inv: Not a Git Repository + Test Import Timeout
296 " 🔵 speech_inv .git Directory: File Reads Timing Out (Network Filesystem Issue)
299 " 🔵 speech_inv .git Files Evicted by iCloud Drive — Content Reads Time Out
300 6:34p 🔵 speech_inv: iCloud Download Unblocks Git — 15 Files Staged, Commit Fails on COMMIT_EDITMSG Timeout
303 " ✅ speech_inv: WavLM Crossing Suite Committed and Pushed to GitHub (commit fbdd180)
308 8:29p 🔴 run_fit_queue.py: `interrupted` UnboundLocalError Fixed in execute_fit Cleanup Path
309 " 🟣 test_full_wavlm_crossing.py: Regression Test for Failed Fit Claim Release Added
310 " 🔵 speech_inv: iCloud Drive Eviction Again Blocking Git Commit After Bug Fix
311 8:46p ⚖️ speech_inv: WavLM Crossing Suite Reduced from 3 Seeds to 1 Seed (162 → 54 Fits)

Access 499k tokens of past work via get_observations([IDs]) or mem-search skill.
</claude-mem-context>