.PHONY: setup test demo estimate pilot project e1 e2 summarize export web-install web-build web-dev mcp

PY = .venv/bin/python
RG = PYTHONPATH=src $(PY) -m retailguard.harness

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev,providers,mcp]"

test:
	$(PY) -m pytest

# offline: stand-in models, no network, nothing spent; fills the viewer with demo data
demo:
	$(RG) demo --n-tasks 5

# offline cost estimate (no API call)
estimate:
	$(RG) estimate

# real API calls (OPENAI_API_KEY in .env)
pilot:
	$(RG) pilot --n-tasks 3 --configs A0 A1 A2

project:
	$(RG) project

e1:
	$(RG) e1 --n-tasks 15 --trials 3

e2:
	$(RG) e2 --n-tasks 15

summarize:
	$(RG) summarize

export:
	$(RG) export

web-install:
	cd web && npm install

web-build:
	cd web && npm run build

web-dev:
	cd web && npm run dev

# expose the retail tools, behind the policy guard, as an MCP server (stdio)
mcp:
	PYTHONPATH=src $(PY) -m retailguard.mcp_server
