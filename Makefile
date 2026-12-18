.PHONY: ci eval baseline farm-eval test audit gold api docker-up terraform-fmt terraform-validate

eval baseline:
	python3 eval/run_eval.py --static

farm-eval:
	python3 -m eval.farm_monitor_eval

gold:
	python3 src/evaluation_data/build_gold_v1.py

audit:
	python3 eval/run_eval.py --static | head -40

ci:
	bash scripts/ci.sh

test:
	python3 -m pytest -m "not slow"

api:
	uvicorn src.api.app:app --host 0.0.0.0 --port 8000

docker-up:
	docker compose up --build

terraform-fmt:
	terraform -chdir=infra/terraform fmt

terraform-validate:
	terraform -chdir=infra/terraform init -backend=false
	terraform -chdir=infra/terraform validate
