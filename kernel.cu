//﻿#ifndef CUDACC
//#define CUDACC
//#endif
#include "cuda.h"
#include "cuda_runtime.h"
#include "cuda_runtime_api.h"
#include "device_launch_parameters.h"
#include "device_functions.h"
#include <vector>
#include <stdio.h>
#include <chrono>
#include <random>
#include <iostream>
#include <cstdio>
#include <functional>
using mat = std::vector<double>;

const int BLOCK_SIZE = 32;

__global__ void multiMatCUDANoBCNoC(float* mat, float* res, int N) {
    int bx = blockIdx.x, by = blockIdx.y, tx = threadIdx.x, ty = threadIdx.y,
        ix = bx * blockDim.x + tx, iy = by * blockDim.y + ty;
    double s = 0;

    __shared__ float as[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float bs[BLOCK_SIZE][BLOCK_SIZE];
    for (int i = 0; i < N / BLOCK_SIZE; i++) {
        as[tx][ty] = mat[(by * BLOCK_SIZE + tx) * N + i * BLOCK_SIZE + ty];
        bs[ty][tx] = mat[(bx * BLOCK_SIZE + tx) * N + i * BLOCK_SIZE + ty];
        /*as[tx][ty] = mat[(bx * BLOCK_SIZE + tx) * N + i * BLOCK_SIZE + ty];
        bs[tx][ty] = mat[(i * BLOCK_SIZE + tx) * N + by * BLOCK_SIZE + ty];*/
        __syncthreads();

        for (int j = 0; j < BLOCK_SIZE; j++) {
            s += as[ty][j] * bs[j][tx];
        }
        __syncthreads();
    }
    res[iy * N + ix] = s;

}

__global__ void multiMatCUDABCC(float* mat, float* res, int N) {
    int bx = blockIdx.x, by = blockIdx.y, tx = threadIdx.x, ty = threadIdx.y,
        ix = bx * blockDim.x + tx, iy = by * blockDim.y + ty;
    double s = 0;

    __shared__ float as[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float bs[BLOCK_SIZE][BLOCK_SIZE];
    for (int i = 0; i < N / BLOCK_SIZE; i++) {
        as[ty][tx] = mat[(by * BLOCK_SIZE + ty) * N + i * BLOCK_SIZE + tx];
        bs[tx][ty] = mat[(bx * BLOCK_SIZE + ty) * N + i * BLOCK_SIZE + tx];
        /*as[tx][ty] = mat[(bx * BLOCK_SIZE + tx) * N + i * BLOCK_SIZE + ty];
        bs[tx][ty] = mat[(i * BLOCK_SIZE + tx) * N + by * BLOCK_SIZE + ty];*/
        __syncthreads();

        for (int j = 0; j < BLOCK_SIZE; j++) {
            s += as[tx][j] * bs[j][ty];
        }
        __syncthreads();
    }
    res[iy * N + ix] = s;

}

__global__ void multiMatCUDANoBCC(float* mat, float* res, int N) {
    int bx = blockIdx.x, by = blockIdx.y, tx = threadIdx.x, ty = threadIdx.y,
        ix = bx * blockDim.x + tx, iy = by * blockDim.y + ty;
    double s = 0;

    __shared__ float as[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float bs[BLOCK_SIZE][BLOCK_SIZE];
    for (int i = 0; i < N / BLOCK_SIZE; i++) {
        as[ty][tx] = mat[(by * BLOCK_SIZE + ty) * N + i * BLOCK_SIZE + tx];
        bs[tx][ty] = mat[(bx * BLOCK_SIZE + ty) * N + i * BLOCK_SIZE + tx];
        /*as[tx][ty] = mat[(bx * BLOCK_SIZE + tx) * N + i * BLOCK_SIZE + ty];
        bs[tx][ty] = mat[(i * BLOCK_SIZE + tx) * N + by * BLOCK_SIZE + ty];*/
        __syncthreads();

        for (int j = 0; j < BLOCK_SIZE; j++) {
            s += as[ty][j] * bs[j][tx];
        }
        __syncthreads();
    }
    res[iy * N + ix] = s;

}

__global__ void multiMatBlockCUDAglobal(float* mat1, float* mat2, float* res, int N) {
    int bx = blockIdx.x, by = blockIdx.y, tx = threadIdx.x, ty = threadIdx.y,
        ix = bx * blockDim.x + tx, iy = by * blockDim.y + ty;
    double s = 0;

    for (int i = 0; i < N; i++) {
        s += mat1[iy * N + i] * mat2[i * N + ix];
    }

    res[iy * N + ix] = s;
}

__global__ void multiMatBlockCUDA(float* mat1, float* mat2, float* res, int N) {
    int bx = blockIdx.x, by = blockIdx.y, tx = threadIdx.x, ty = threadIdx.y,
        ix = bx * blockDim.x + tx, iy = by * blockDim.y + ty;
    double s = 0;
    __shared__ float as[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float bs[BLOCK_SIZE][BLOCK_SIZE];
    for (int i = 0; i < N / BLOCK_SIZE; i++) {
        as[ty][tx] = mat1[(by * BLOCK_SIZE + ty) * N + i * BLOCK_SIZE + tx];
        bs[ty][tx] = mat2[(i * BLOCK_SIZE + ty) * N + bx * BLOCK_SIZE + tx];

        __syncthreads();

        for (int j = 0; j < BLOCK_SIZE; j++) {
            s += as[ty][j] * bs[j][tx];
        }
        __syncthreads();
    }
    res[iy * N + ix] = s;
}


float Random(float min, float max) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(min, max);
    float s = dis(gen);
    return s;
}

void RandMat(float* m, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            m[i * N + j] = Random(-0.5, 0.5);
        }
    }
}

//double norm(float* s, int N) {
//    double sum = 0;
//    for (int i = 0; i < N; i++) {
//        for (int j = 0; j < N; j++) {
//            sum += abs(s[i * N + j]);
//        }
//    }
//    return sqrt(sum);
//}

void multiMat(float* A, float* B, float* res, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float s = 0;
            for (int k = 0; k < N; k++) {
                s += A[i * N + k] * B[k * N + j];
            }
            res[i * N + j] = s;
        }
    }
}
#define cudaCheckError() {                                          \
 cudaError_t e=cudaGetLastError();                                 \
 if(e!=cudaSuccess) {                                              \
   printf("Cuda failure %s:%d: '%s'\n",__FILE__,__LINE__,cudaGetErrorString(e));           \
   exit(0); \
 }                                                                 \
}

void computeElapseTime(float* mat, int N, void(*f)(float*, float*, int), char* s) {
    dim3 blockSize = dim3(BLOCK_SIZE, BLOCK_SIZE), gridSize = dim3(N / BLOCK_SIZE, N / BLOCK_SIZE);
    std::cout << N << ": " << s << std::endl;
    cudaEvent_t startCompute, stopCompute, startCopy, stopCopy, startRes, stopRes;
    float* res = new float[N * N];
    float copyTime = 0, computeTime = 0, resTime = 0;

    cudaEventCreate(&startCopy);
    cudaEventCreate(&stopCopy);
    cudaEventCreate(&startCompute);
    cudaEventCreate(&stopCompute);
    cudaEventCreate(&startRes);
    cudaEventCreate(&stopRes);

    float* mat_d, * res_d;
    cudaEventRecord(startCopy);
    cudaMalloc(&mat_d, N * N * sizeof(float));
    cudaMalloc(&res_d, N * N * sizeof(float));
    cudaMemcpy(mat_d, mat, N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(stopCopy);
    cudaEventSynchronize(stopCopy);
    cudaEventElapsedTime(&copyTime, startCopy, stopCopy);
    std::cout << "Copy time: " << copyTime << std::endl;

    cudaEventRecord(startCompute);
    f << <gridSize, blockSize >> > (mat_d, res_d, N);
    cudaEventRecord(stopCompute);
    cudaEventSynchronize(stopCompute);
    cudaEventElapsedTime(&computeTime, startCompute, stopCompute);

    cudaEventRecord(startRes);
    cudaMemcpy(res, res_d, N * N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stopRes);
    cudaEventSynchronize(stopRes);
    cudaEventElapsedTime(&resTime, startRes, stopRes);
    std::cout << "ResTime: " << resTime << std::endl;
    std::cout << "Memory exchange time: " << copyTime + resTime << std::endl;
    std::cout << "Compute time: " << computeTime << std::endl;
    std::cout << "Full time" << computeTime + copyTime + resTime << std::endl;
    std::cout << "///////////////////////////////////////////////////////////" << std::endl;
}

void computeElapseTime(float* mat, int N, void(*f)(float*, float*, float*, int), char* s) {
    dim3 blockSize = dim3(BLOCK_SIZE, BLOCK_SIZE), gridSize = dim3(N / BLOCK_SIZE, N / BLOCK_SIZE);
    std::cout << N << ": " << s << std::endl;
    cudaEvent_t startCompute, stopCompute, startCopy, stopCopy, startRes, stopRes;
    float* res = new float[N * N];
    float copyTime = 0, computeTime = 0, resTime = 0;

    cudaEventCreate(&startCopy);
    cudaEventCreate(&stopCopy);
    cudaEventCreate(&startCompute);
    cudaEventCreate(&stopCompute);
    cudaEventCreate(&startRes);
    cudaEventCreate(&stopRes);

    float* mat_d, * res_d;
    cudaEventRecord(startCopy);
    cudaMalloc(&mat_d, N * N * sizeof(float));
    cudaMalloc(&res_d, N * N * sizeof(float));
    cudaMemcpy(mat_d, mat, N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(stopCopy);
    cudaEventSynchronize(stopCopy);
    cudaEventElapsedTime(&copyTime, startCopy, stopCopy);
    std::cout << "Copy time: " << copyTime << std::endl;

    cudaEventRecord(startCompute);
    f << <gridSize, blockSize >> > (mat_d, mat_d, res_d, N);
    cudaEventRecord(stopCompute);
    cudaEventSynchronize(stopCompute);
    cudaEventElapsedTime(&computeTime, startCompute, stopCompute);

    cudaEventRecord(startRes);
    cudaMemcpy(res, res_d, N * N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stopRes);
    cudaEventSynchronize(stopRes);
    cudaEventElapsedTime(&resTime, startRes, stopRes);
    std::cout << "ResTime: " << resTime << std::endl;
    std::cout << "Memory exchange time: " << copyTime + resTime << std::endl;
    std::cout << "Compute time: " << computeTime << std::endl;
    std::cout << "Full time" << computeTime + copyTime + resTime << std::endl;
    std::cout << "///////////////////////////////////////////////////////////" << std::endl;
}

int main()
{
    //cudaEvent_t startCuda, stopCuda, startCopy, stopCopy;
    srand(time(0));
    //int N = 4096;
    /*int q = 1;
    int N = 256;
    dim3 blockSize = dim3(BLOCK_SIZE, BLOCK_SIZE), gridSize = dim3(N / BLOCK_SIZE, N / BLOCK_SIZE);*/
    int Narr[1] = { 4096};
    /*float* resT = new float[Narr[0] * Narr[0]];
    float* res = new float[Narr[0] * Narr[0]];
    float* A = new float[Narr[0] * Narr[0]];
    RandMat(A, Narr[0]);
    float* A_T = new float[Narr[0] * Narr[0]];
    for (int i = 0; i < Narr[0]; i++) {
        for (int j = 0; j < Narr[0]; j++) {
            A_T[j * Narr[0] + i] = A[i * Narr[0] + j];
        }
    }
    float* A_d, *A_T_d, *res_d;
    cudaMalloc(&A_d, Narr[0] * Narr[0] * sizeof(float));
    cudaMalloc(&A_T_d, Narr[0] * Narr[0] * sizeof(float));
    cudaMalloc(&res_d, Narr[0] * Narr[0] * sizeof(float));
    cudaMemcpy(A_d, A, Narr[0] * Narr[0] * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(A_T_d, A_T, Narr[0] * Narr[0] * sizeof(float), cudaMemcpyHostToDevice);
    multiMatBlockCUDA<<<gridSize, blockSize>>>(A_d, A_T_d, res_d, Narr[0]);
    cudaMemcpy(resT, res_d, Narr[0] * Narr[0] * sizeof(float), cudaMemcpyDeviceToHost);

    multiMatCUDABCC<<<gridSize, blockSize>>>(A_d, res_d, Narr[0]);
    cudaMemcpy(res, res_d, Narr[0] * Narr[0] * sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << norm(res, Narr[0] ) << " " << norm(resT, Narr[0]) << std::endl;*/

    for (int N : Narr) {
        float* A = new float[N * N]; RandMat(A, N);
        std::cout << N << " **************************************************************** " << std::endl;
        /*computeElapseTime(A, N, multiMatBlockCUDAglobal, "No bank conflict no coalesing GLOBAL");
        computeElapseTime(A, N, multiMatBlockCUDA, "No bank conflict no coalesing SHARED");*/
        computeElapseTime(A, N, multiMatCUDANoBCNoC, "No bank conflict no coalesing");
        computeElapseTime(A, N, multiMatCUDABCC, "Bank conflict coalesing");
        computeElapseTime(A, N, multiMatCUDANoBCC, "No bank conflict coalesing");
        delete[] A;
    }
    /*float* res = new float[N * N];
    unsigned int timer;
    float* A_d, * res_d;
    cudaMalloc(&A_d, N * N * sizeof(float));
    cudaMalloc(&res_d, N * N * sizeof(float));
    cudaEventCreate(&startCopy);
    cudaEventCreate(&stopCopy);

    cudaEventRecord(startCopy);
    cudaMemcpy(A_d, A, N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(stopCopy);

    cudaEventCreate(&startCuda);
    cudaEventCreate(&stopCuda);
    cudaEventRecord(startCuda);

    for (int i = 0; i < 1; i++) {
        multiMatBlockCUDA << <gridSize, blockSize >> > (A_d, A_d, res_d, N);
    }
    cudaEventRecord(stopCuda);
    cudaEventSynchronize(stopCuda);
    cudaMemcpy(res, res_d, N * N * sizeof(float), cudaMemcpyDeviceToHost);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, startCopy, stopCopy);
    std::cout << "Cuda Time of copy: " << milliseconds << " miliseconds\n";
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, startCuda, stopCuda);
    std::cout << "Cuda Time of computation: " << milliseconds << " miliseconds\n";

    std::cout << "\n";

    delete[] res;*/
    //delete[] A;

    return 0;
}