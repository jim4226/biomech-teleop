# biomech-teleop - common tasks. The core needs only Python 3 and a C++17
# compiler; `make figures` additionally needs matplotlib (pip install -e .[demo]).

.PHONY: all test test-py test-cpp demo figures cpp-demo clean

all: test

test: test-py test-cpp

test-py:
	cd python && python3 -m unittest discover -s tests -p "test_*.py" -v

test-cpp:
	cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
	cmake --build cpp/build -j
	cd cpp/build && ctest --output-on-failure

demo:
	python3 demo/run_pipeline.py

figures:
	python3 demo/make_figures.py

cpp-demo: test-cpp
	./cpp/build/biomech_demo

clean:
	rm -rf cpp/build demo/data/*.csv
	find python demo -name __pycache__ -type d -prune -exec rm -rf {} +
