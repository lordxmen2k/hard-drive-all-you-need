PYTHON ?= python3

.PHONY: paper gates verify test eval figures clean

paper:
	sh build/build.sh

gates:
	$(PYTHON) build/check_manuscript.py

verify:
	$(PYTHON) build/verify.py

test:
	$(PYTHON) -m pytest tests/ -q

figures:
	$(PYTHON) tools/make_figures.py

eval:
	$(PYTHON) tools/eval_wt2.py data/wt2.lex
	$(PYTHON) tools/eval_wt2.py data/wt2_bigram.lex
	$(PYTHON) tools/eval_qa.py
	$(PYTHON) tools/eval_btree.py

clean:
	rm -f paper/main.aux paper/main.log paper/main.out paper/main.pdf \
	      paper/_main.stdout
