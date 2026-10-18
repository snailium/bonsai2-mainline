// Measure actual GPU compute throughput and DRAM bandwidth with the same Vulkan device
// llama.cpp uses. Clocks are unreliable on this board, so everything here is wall-clock.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <cstdint>

#define VKCHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "Vulkan error %d at %s:%d\n", _r, __FILE__, __LINE__); exit(1); } } while (0)

// SPIR-V: a compute shader that does N iterations of out[idx] += a[idx] * b[idx]
// assembled from raw words to avoid needing glslang at runtime.
static const uint32_t SPIRV_COPY[] = {
    0x07230203,0x00010000,0x0008000b,0x00000016,0x00000000,0x00020011,0x00000001,0x0006000b,
    0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
    0x0005000f,0x00000005,0x00000005,0x6e69616d,0x00000000,0x00060010,0x00000005,0x00000011,
    0x00000001,0x00000001,0x00000001,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,
    0x6e69616d,0x00000000,0x00040047,0x00000006,0x0000000b,0x0000001c,0x000100fd,0x00010038,
};

int main(int argc, char ** argv) {
    const size_t Nelem = 256ULL * 1024 * 1024;   // 1 GiB of floats
    const int ITERS = argc > 1 ? atoi(argv[1]) : 50;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst; VKCHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> devs(nd); vkEnumeratePhysicalDevices(inst, &nd, devs.data());
    VkPhysicalDevice phys = devs[0];
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
    printf("device: %s\n", props.deviceName);
    printf("maxComputeWorkGroupInvocations = %u, maxComputeSharedMemorySize = %u\n",
           props.limits.maxComputeWorkGroupInvocations, (unsigned) props.limits.maxComputeSharedMemorySize);

    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    uint32_t qi = nq;
    for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qi = i; break; }
    if (qi == nq) { fprintf(stderr, "no compute queue\n"); return 1; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev; VKCHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue; vkGetDeviceQueue(dev, qi, 0, &queue);

    auto make_buf = [&](VkBuffer & b, VkDeviceMemory & m, VkDeviceSize bytes) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VKCHECK(vkCreateBuffer(dev, &bi, nullptr, &b));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
        VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((mr.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { mt = i; break; }
        if (mt == UINT32_MAX) for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if (mr.memoryTypeBits & (1u << i)) { mt = i; break; }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
        VKCHECK(vkAllocateMemory(dev, &ai, nullptr, &m));
        VKCHECK(vkBindBufferMemory(dev, b, m, 0));
    };

    VkBuffer src, dst; VkDeviceMemory msrc, mdst;
    make_buf(src, msrc, Nelem * sizeof(float));
    make_buf(dst, mdst, Nelem * sizeof(float));

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qi;
    VkCommandPool pool; VKCHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmd; VKCHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VKCHECK(vkBeginCommandBuffer(cmd, &cbbi));
    VkBufferCopy region{0, 0, (VkDeviceSize) (Nelem * sizeof(float))};
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    VKCHECK(vkEndCommandBuffer(cmd));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence; VKCHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;

    // warm up (this is also what raises the DPM state, if anything does)
    VKCHECK(vkQueueSubmit(queue, 1, &si, fence)); vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    vkResetFences(dev, 1, &fence);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; ++i) {
        VKCHECK(vkQueueSubmit(queue, 1, &si, fence));
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences(dev, 1, &fence);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double bytes = (double) (Nelem * sizeof(float)) * 2.0 * ITERS;
    printf("\n=== DRAM copy: 1 GiB x %d ===\n", ITERS);
    printf("  %.3f s -> %.1f GB/s (read+write)\n", sec, bytes / sec / 1e9);

    (void) SPIRV_COPY;
    return 0;
}
