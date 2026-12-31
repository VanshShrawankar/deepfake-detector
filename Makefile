PYTHON ?= .venv/bin/python

.PHONY: finalize test web go-public

# After downloading version 2 from Kaggle to ~/Downloads. See scripts/finalize.py for ARGS.
finalize:
	$(PYTHON) -m scripts.finalize $(ARGS)

# Let search engines list the website. Asks first, then tests, commits and pushes.
go-public:
	$(PYTHON) -m scripts.go_public $(ARGS)

test:
	$(PYTHON) -m pytest -q

# The finished website on http://localhost:3100
web:
	cd web && npm run build && npm run preview
