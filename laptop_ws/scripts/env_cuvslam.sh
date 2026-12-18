cuda_wheel_libs="$HOME/.local/lib/python3.10/site-packages/nvidia"
cuda12_solver=/usr/local/lib/python3.10/dist-packages/nvidia_cusolver_cu12-11.7.1.2-py3.10-linux-x86_64.egg/nvidia/cusolver/lib
cuda12_paths="$cuda12_solver:$cuda_wheel_libs/cusparse/lib:$cuda_wheel_libs/cublas/lib:$cuda_wheel_libs/nvjitlink/lib:$cuda_wheel_libs/cuda_runtime/lib"
export LD_LIBRARY_PATH="$cuda12_paths${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
