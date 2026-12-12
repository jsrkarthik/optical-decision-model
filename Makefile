.PHONY: ingest status
ingest:
	PYTHONPATH=src python3 -m odm.ingest --config datasets.yaml --out data/raw

status:
	@cat data/raw/DATA_STATUS.md
