#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void softmax_kernel(const float* input, float* output, int N) {
    // Write the float32 results into output; this kernel returns no value.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    if(idx < N){

        float max_val = -FLT_MAX;
        for (int i = 0; i < N; i++) {
            if (input[i] > max_val) {
                max_val = input[i];
            }
        }
        
        for(int i = 0; i < N; i++){
            sum += exp(input[i] - max_val);
        }

        output[idx] = exp(input[idx] - max_val) / sum;
        
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    softmax_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}