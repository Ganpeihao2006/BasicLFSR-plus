# FlatLight Codex Agent Kit

This starter kit configures a project-specific multi-agent workflow for the FlatLight iCAN camera-array project.

## Included

- root `AGENTS.md`
- `.codex/config.toml`
- 7 custom project agents
- 6 reusable project skills
- directory-level safety instructions
- project state / claim-evidence templates
- starter prompts for M1

## Install

Copy the contents of this folder into the root of your FlatLight Git repository.

Expected core layout:

```text
FlatLight/
├── AGENTS.md
├── .codex/
│   ├── config.toml
│   └── agents/
├── .agents/
│   └── skills/
├── research/
├── experiments/
├── hardware/
├── data/
├── ican/
└── prompts/
```

Launch Codex from the repository (or a subdirectory inside it).

## First run

Do not start by modifying EPIT.

Open `research/project_state.md`, then use the prompt in:

`prompts/00_start_m1.txt`

After the plan is accepted, use:

`prompts/01_reproduce_upstream.txt`

Only after upstream reproduction is trustworthy, use:

`prompts/02_sparse_3x3.txt`

## Useful Codex controls

- `/agent` — inspect/switch spawned agent threads.
- `/skills` — inspect/choose available skills.
- Project agents live in `.codex/agents/`.
- Project skills live in `.agents/skills/`.

## Permission note

The root config uses `sandbox_mode = "workspace-write"` so implementation/data/experiment agents can create project artifacts.
The `reviewer` agent overrides this to `read-only`.

Keep normal approval/permission protections enabled for destructive or external actions.

## MCP note

The config enables the official OpenAI developer-docs MCP only.
Do not add random MCP servers merely because they exist. Add literature/hardware/GitHub integrations only after you have verified the server, authentication model and permissions.

## Recommended M1 acceptance gate

Do not move to real hardware until:
1. upstream EPIT-SSR is reproduced or differences are explained;
2. 3×3 inference/training is stable;
3. a fair single-image baseline exists;
4. metrics and controlled visual crops are saved;
5. the reviewer returns PASS or a justified CONDITIONAL PASS.
