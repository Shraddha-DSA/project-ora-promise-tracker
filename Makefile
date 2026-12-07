.PHONY: eval test data scale
eval:          ## one command: full evaluation table (skips models that are unavailable, with the reason)
	python run_evaluation.py
test:          ## 65 tests, standard library only
	python -m unittest discover -s tests -t .
data:          ## rebuild + validate the dataset from data/source/chats.txt
	python data/build_dataset.py
scale:         ## closing-stage throughput vs. the original O(P x M) implementation
	python scripts/scale_bench.py
