#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <math.h>


#define CHECK_CUDA(x) AT_ASSERTM(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) AT_ASSERTM(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)


template <typename scalar_t>
__global__ void calculate_elliposid_sdf_kernel(
    const scalar_t* __restrict__ centers,
    const scalar_t* __restrict__ axes,
    const scalar_t* __restrict__ rotations,
    const scalar_t* __restrict__ querypoints,
    
    scalar_t* __restrict__ sdfall,
    int ellipsoidsnum,
    int pointsnum

) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = ellipsoidsnum * pointsnum;

    if(idx >= total_elements) return;

    int e_id = idx % ellipsoidsnum;                     //threadIdx.x
    int p_id = (idx / ellipsoidsnum) % pointsnum;       //blockIdx.x

    // printf("%d %d\n", e_id - threadIdx.x, p_id - blockIdx.x);

    int sdfall_id = e_id * pointsnum + p_id;

    // // elliposid 的 center 定义
    // int center_0 = (e_id * 3) + 0;
    // int center_1 = (e_id * 3) + 1;
    // int center_2 = (e_id * 3) + 2;

    // // elliposid 的 axes 定义
    // int axes_0 = (e_id * 3) + 0;
    // int axes_1 = (e_id * 3) + 1;
    // int axes_2 = (e_id * 3) + 2;    

    // // elliposid 的 rotations 定义
    // int rotations_00 = e_id * 3 * 3 + 0 * 3 + 0;
    // int rotations_01 = e_id * 3 * 3 + 0 * 3 + 1;
    // int rotations_02 = e_id * 3 * 3 + 0 * 3 + 2;

    // int rotations_10 = e_id * 3 * 3 + 1 * 3 + 0;
    // int rotations_11 = e_id * 3 * 3 + 1 * 3 + 1;
    // int rotations_12 = e_id * 3 * 3 + 1 * 3 + 2;

    // int rotations_20 = e_id * 3 * 3 + 2 * 3 + 0;
    // int rotations_21 = e_id * 3 * 3 + 2 * 3 + 1;
    // int rotations_22 = e_id * 3 * 3 + 2 * 3 + 2;

    // // point 的 坐标定义
    // int point_0 = (p_id * 3) + 0;
    // int point_1 = (p_id * 3) + 1;
    // int point_2 = (p_id * 3) + 1;


    float p[3];
    // 计算 p = point - center
    #pragma unroll
    for (int i = 0; i < 3; i++)
    {
        p[i] = querypoints[p_id * 3 + i] - centers[e_id * 3 + i];
    }

    float p_local[3] = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            // rotation[j*3 + i] 表示 rotation[j, i]
            // p_local[i] += rotation[j * 3 + i] * p[j];
            p_local[i] += rotations[e_id * 3 * 3 + j * 3 + i] * p[j];
        }
    }

    // 计算椭球的signed distance function值
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; i++)
    {
        float term = p_local[i] / axes[e_id * 3 + i];
        sum += term * term;
    }

    sdfall[sdfall_id] = sqrtf(sum) - 1.0f;

}



torch::Tensor mysdfcreate_cuda(
    torch::Tensor centers,
    torch::Tensor axes,
    torch::Tensor rotations,
    torch::Tensor querypoints
) {

    CHECK_INPUT(centers);
    CHECK_INPUT(axes);
    CHECK_INPUT(rotations);
    CHECK_INPUT(querypoints);

    int ellipsoidsnum = centers.size(0);
    int pointsnum = querypoints.size(0);

    std::vector<int64_t> sdfall_size = {ellipsoidsnum , pointsnum};
    torch::Tensor sdfall = torch::zeros(sdfall_size, centers.options());
    
    // std::vector<int64_t> sdf_size = {pointsnum};
    // torch::Tensor sdf = torch::zeros(sdf_size, centers.options());

    // 计算每个点在不同的形状上的值

    int threads = ellipsoidsnum;
    int blocks = pointsnum;

    // dim3 blockDim(16, 16);
    // dim3 gridDim((ellipsoidsnum + blockDim.x -1) / blockDim.x,
    //              (pointsnum + blockDim.y - 1) / blockDim.y);


    AT_DISPATCH_FLOATING_TYPES(querypoints.scalar_type(), "calculate_elliposid_sdf_cuda", ([&] {
        calculate_elliposid_sdf_kernel<scalar_t><<<blocks, threads>>>(
            centers.data_ptr<scalar_t>(),
            axes.data_ptr<scalar_t>(),
            rotations.data_ptr<scalar_t>(),
            querypoints.data_ptr<scalar_t>(),
            sdfall.data_ptr<scalar_t>(),
            ellipsoidsnum,
            pointsnum
        );
    }));


    return sdfall;
}





PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mysdfcreate", &mysdfcreate_cuda, "mysdfcreate(CUDA)");

}

