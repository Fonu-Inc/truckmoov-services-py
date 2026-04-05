.PHONY: proto build run test

IMAGE_NAME ?= route-solver
GRPC_PORT  ?= 50051

proto:
	mkdir -p generated
	python -m grpc_tools.protoc \
		-I proto \
		--python_out=generated \
		--grpc_python_out=generated \
		proto/solver.proto
	touch generated/__init__.py
	sed -i 's/^import solver_pb2/from generated import solver_pb2/' generated/solver_pb2_grpc.py

build:
	docker build -t $(IMAGE_NAME) .

run:
	docker run --rm -p $(GRPC_PORT):$(GRPC_PORT) \
		-e GRPC_PORT=$(GRPC_PORT) \
		$(IMAGE_NAME)

test:
	pytest tests/ -v
