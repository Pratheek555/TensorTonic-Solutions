#include <cuda_runtime.h>
#include <math.h>

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float mean = 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < N; i++) {
            sum += input[row * N + i];
        }
        mean = sum / N;

        float variance = 0.0f;
        float sum_var = 0.0f;
        for (int j = 0; j < N; j++) {
            float diff = input[row * N + j] - mean;
            sum_var += diff * diff;
        }
        variance = sum_var / N;

        output[row * N + col] = ((input[row * N + col] - mean) / sqrtf(variance + eps)) * gamma[col] + beta[col];
    }
}

extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    layer_norm_kernel<<<blocks, threads>>>(input, gamma, beta, output, M, N, eps);
    cudaDeviceSynchronize();
}
