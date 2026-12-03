// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
#include <torch/extension.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <ATen/cuda/CachingHostAllocator.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

int64_t copy_dma_batch(const std::vector<torch::Tensor>& destinations,
                       const std::vector<torch::Tensor>& sources,
                       const std::vector<uintptr_t>& dependencies,
                       int64_t chunk_bytes) {
    TORCH_CHECK(destinations.size() == sources.size() && sources.size() == dependencies.size(),
                "Native DMA descriptor counts must match");
    TORCH_CHECK(chunk_bytes >= 0, "Native DMA chunk size must be non-negative");
    if (sources.empty()) return 0;
    const auto& destination = destinations.front();
    const auto& source = sources.front();
    const bool h2d = destination.is_cuda();
    const auto& device = h2d ? destination : source;
    TORCH_CHECK(device.is_cuda(), "Native DMA requires CPU <-> CUDA");
    c10::cuda::CUDAGuard guard(device.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(device.get_device());
    // Validate the entire batch and protect all allocations before submitting
    // any copy. A bad later descriptor cannot partially overwrite the batch.
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto& dst = destinations[i];
        const auto& src = sources[i];
        const auto& gpu = h2d ? dst : src;
        const auto& host = h2d ? src : dst;
        TORCH_CHECK(gpu.device() == device.device() && host.device().is_cpu(),
                    "Native DMA batch requires one CUDA device and one direction");
        TORCH_CHECK(dst.scalar_type() == at::kByte && src.scalar_type() == at::kByte,
                    "Native DMA transfers raw uint8 storage only");
        TORCH_CHECK(dst.is_contiguous() && src.is_contiguous(), "Native DMA requires contiguous storage");
        TORCH_CHECK(dst.numel() == src.numel(), "Native DMA sizes must match");
        if (!src.numel()) continue;
        TORCH_CHECK(host.is_pinned(), "Native DMA requires pinned host memory");
        TORCH_CHECK(at::cuda::CachingHostAllocator_recordEvent(
                        host.data_ptr(), host.storage().data_ptr().get_context(), stream),
                    "Native DMA requires a PyTorch-managed pinned allocation");
        c10::cuda::CUDACachingAllocator::recordStream(gpu.storage().data_ptr(), stream);
    }
    const auto kind = h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    int64_t copies = 0;
    uintptr_t previous = 0;
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto dependency = dependencies[i];
        if (dependency && dependency != previous) {
            C10_CUDA_CHECK(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(dependency), 0));
            previous = dependency;
        }
        const int64_t bytes = sources[i].numel();
        const int64_t chunk = chunk_bytes ? chunk_bytes : bytes;
        auto* dst = static_cast<char*>(destinations[i].data_ptr());
        const auto* src = static_cast<const char*>(sources[i].data_ptr());
        for (int64_t offset = 0; offset < bytes;) {
            const int64_t count = std::min(chunk, bytes - offset);
            C10_CUDA_CHECK(cudaMemcpyAsync(dst + offset, src + offset, count, kind, stream));
            offset += count;
            ++copies;
        }
    }
    return copies;
}

int64_t copy_dma(torch::Tensor destination, torch::Tensor source, int64_t chunk_bytes) {
    return copy_dma_batch({destination}, {source}, {0}, chunk_bytes);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("copy_dma", &copy_dma, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("copy_dma_batch", &copy_dma_batch, pybind11::call_guard<pybind11::gil_scoped_release>());
}
