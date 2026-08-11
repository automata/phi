# φ

Phi is an open source *Swiss army knife* for AI coding. Minimalist and modular, you can run it in
a Jupyter notebook to research neurosymbolic training loops mixing system-1 and system-2 models;
or you can run it as a replacement to Claude Code.

It's also an educational project, built in the public, demystifying how AI agents are built from scratch.

# Roadmap

- [ ] Minimalist and modular: run it in a Jupyter notebook, in a training loop or as a standalone AI coding agent CLI
- [ ] RLM-inspired Python REPL as a tool
- [ ] Continual Harness: skills, subagents, tools, memory, etc are considered as firtst actors and can be manipulated by the agent
- [ ] Enables neurosymbolic training loops: mix system-1 and system-2 while seeing the agent as a black box
- [ ] Enables code factories
- [ ] Sessions stored as JSONL tree, available to the harness to query and manipulate it
- [ ] Communication between agents (inspired by ADK)
- [ ] Sandbox-able agents (local Docker/Podman, or remote Modal, Fly.io)
- [ ] CLI and Web clients to monitor agents, code diffs, sandboxes, etc

## Installation

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

Then run with:

```bash
phi
```

