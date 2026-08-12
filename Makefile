# biomech-teleop - common tasks. The core needs only Python 3 and a C++17
# compiler; `make figures` additionally needs matplotlib (pip install -e .[demo]).

.PHONY: all test test-py test-physionet-fixture test-cpp demo figures benchmark-physionet-trial benchmark-physionet-cohort clean

all: test

test: test-py test-cpp

test-py:
	cd python && python3 -m unittest discover -s tests -p "test_*.py" -v

# Network-free contract tests over generated dataset-shaped CSV fixtures.
test-physionet-fixture:
	cd python && python3 -m unittest discover -s tests -p "test_physionet_*.py" -v

test-cpp:
	cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
	cmake --build cpp/build -j
	cd cpp/build && ctest --output-on-failure

demo:
	python3 demo/run_pipeline.py

figures:
	python3 demo/make_figures.py

# Single-trial measured-data smoke evaluation. Both paths must point into an
# already downloaded/extracted PhysioNet dataset; this is not the frozen
# 54-subject cross-validation benchmark, CI never runs it, and it cannot fetch.
benchmark-physionet-trial:
	@test -n "$(JOINT_ANGLES)" || (echo "JOINT_ANGLES is required" && exit 2)
	@test -n "$(FORCE_PLATE)" || (echo "FORCE_PLATE is required" && exit 2)
	PYTHONPATH=python python3 -m biomech_teleop.cli.physionet_benchmark "$(JOINT_ANGLES)" "$(FORCE_PLATE)"

# Canonical cohort evaluation over user-downloaded, checksum-verified inputs.
# The output must live outside the raw Dataset directory.
benchmark-physionet-cohort:
	@test -n "$(DATASET_ROOT)" || (echo "DATASET_ROOT is required" && exit 2)
	@test -n "$(CHECKSUMS)" || (echo "CHECKSUMS is required" && exit 2)
	@test -n "$(OUTPUT)" || (echo "OUTPUT is required" && exit 2)
	PYTHONPATH=python python3 -m biomech_teleop.cli.physionet_cohort "$(DATASET_ROOT)" --config benchmarks/physionet_gait/config.json --checksums "$(CHECKSUMS)" --output "$(OUTPUT)"

cpp-demo: test-cpp
	./cpp/build/biomech_demo

clean:
	rm -rf cpp/build python/**/__pycache__ python/**/*.pyc demo/data/*.csv
