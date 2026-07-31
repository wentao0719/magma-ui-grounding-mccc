# Generative AI Usage Log

This log accompanies the Visual Media final report. It records how generative AI
supported the work and which decisions remained the student's responsibility.

## Tool used

- OpenAI Codex / ChatGPT

## Main purposes

- Interpreting the course assignment requirements.
- Planning a minimal, reproducible Magma deployment on the Genkai
  supercomputer.
- Diagnosing PJM resource allocation and selecting an H100 MIG resource group.
- Preparing Python scripts for 4-bit Magma inference.
- Designing controlled synthetic UI failure cases.
- Preparing a paired clean-versus-blur follow-up to address the original
  target-position confound.
- Implementing result parsing, Mark-Coordinate Consistency Correction, summary
  tables, and report figures.
- Checking command output and identifying reproducibility issues.
- Assisting with the organization and wording of the final report.

## Decisions and revisions made by the student

- Selected Magma as the target paper and UI grounding as the experimental task.
- Executed all Genkai commands and verified the model outputs.
- Confirmed the execution environment and available project storage.
- Reviewed pilot results and accepted or rejected proposed failure hypotheses.
- Rejected the small-target hypothesis after Magma remained correct at 14 px.
- Reviewed failed multi-image and single-image enhancement pilots.
- Requested and executed the paired blur supplement, inspected its eight raw
  responses, and accepted that it supports mark degradation more strongly than
  downstream action degradation.
- Chose MCCC as the final improvement based on observed mark-coordinate
  conflicts.
- Independently reviewed and revised the final report, claims, figures, and
  source-code release, and takes responsibility for the submitted work.

## Notes

- AI-generated text is not submitted verbatim without student review.
- The experimental outputs were produced by locally running the public
  Magma-8B weights on Genkai, not by calling a hosted prediction API.
