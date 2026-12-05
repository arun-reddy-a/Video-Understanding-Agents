---
name: colab-operator
description: Run Python scripts or notebooks on Google Colab CPU/GPU/TPU sessions, mount Google Drive, transfer artifacts, and manage session lifecycle through the official `colab` CLI.
---

# Google Colab operator

Use the installed official `colab` CLI for remote compute while keeping source code in the local repository.

## Session workflow

- Inspect `colab help <command>` before relying on flags that may vary by CLI version.
- Use a descriptive named session: `colab new -s <name> [--gpu T4]`. Creating a session can consume paid compute units.
- Prefer `colab exec -s <name> -f <local-script-or-notebook>` for repeatable work. Local files are transmitted to the runtime; a separate upload is not required.
- Install runtime dependencies with `colab install -s <name> -r requirements.txt` or explicit package names.
- Use `/content` for fast temporary runtime storage.
- Always stop an unneeded runtime with `colab stop -s <name>`. Never create or retain a billable session beyond the user's requested work.

## Google Drive

- Drive mounting requires the user at an interactive terminal. Ask the user to run `colab drivemount -s <name>`; do not run it from a non-interactive agent shell.
- The default mount is `/content/drive`; durable user files normally live under `/content/drive/MyDrive/`.
- Do not assume Drive is mounted. Verify the target path from the runtime before reading or writing data.
- Avoid training directly against thousands of small Drive files. Copy an archive or dataset to `/content`, work locally, then copy checkpoints and final artifacts back to Drive.
- Mounting Drive gives code on that runtime broad access to the user's Drive. Do not expose credentials or write outside the path needed for the task.

## Files and recovery

- Use `colab upload`, `colab download`, and `colab log` when explicit transfer or a replayable notebook/history is needed.
- Use `colab status -s <name>` and `colab sessions` for diagnosis before creating a replacement runtime.
- If a kernel is wedged, try `colab restart-kernel -s <name>`; if the backend has reclaimed the VM, create a new named session.
- Treat runtime-local files as ephemeral. Keep source in Git and durable datasets/checkpoints/results in Drive or download them locally.

## Interactive boundaries

- Do not invoke `colab drivemount`, VM-side authentication, a bare interactive SSH command, or an interactive REPL from a non-interactive Codex command.
- Never assume a requested accelerator is available; Colab hardware and limits vary. Report allocation failures and offer T4 or CPU as a fallback.
