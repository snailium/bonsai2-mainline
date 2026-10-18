// Honest DRAM bandwidth per memory heap: 1 GiB buffers, one copy per submit, no reuse.
// The previous attempt reused one pair of buffers 20x inside a single command buffer and
// produced 39 TB/s, which is not physically possible - the copies were evidently coalesced.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>

#define CK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { \
    fprintf(stderr, "vk err %d @%d\n", r, __LINE__); exit(1); } } while (0)

int main() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst; CK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n); vkEnumeratePhysicalDevices(inst, &n, devs.data());
    VkPhysicalDevice phys = devs[0];

    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    printf("heaps:\n");
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i)
        printf("  [%u] %.0f MiB %s\n", i, mp.memoryHeaps[i].size / 1048576.0,
               (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "device-local" : "");

    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    uint32_t qi = 0;
    for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) { qi = i; break; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev; CK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue; vkGetDeviceQueue(dev, qi, 0, &queue);

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.queueFamilyIndex = qi;
    VkCommandPool pool; CK(vkCreateCommandPool(dev, &cp, nullptr, &pool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmd; CK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fen; CK(vkCreateFence(dev, &fci, nullptr, &fen));

    const VkDeviceSize bytes = 1024ull * 1024 * 1024;   // 1 GiB, far beyond any cache

    // only the two heaps this board exposes, via one type each
    for (uint32_t mt : {0u, 2u}) {
        if (mt >= mp.memoryTypeCount) continue;
        const auto & t = mp.memoryTypes[mt];
        const auto & h = mp.memoryHeaps[t.heapIndex];
        VkBuffer bufs[2]; VkDeviceMemory mems[2]; bool ok = true;
        for (int k = 0; k < 2 && ok; ++k) {
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = bytes;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            CK(vkCreateBuffer(dev, &bi, nullptr, &bufs[k]));
            VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, bufs[k], &mr);
            if (!(mr.memoryTypeBits & (1u << mt))) { ok = false; break; }
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
            if (vkAllocateMemory(dev, &ai, nullptr, &mems[k]) != VK_SUCCESS) { ok = false; break; }
            CK(vkBindBufferMemory(dev, bufs[k], mems[k], 0));
        }
        if (!ok) { printf("  type %u: alloc failed\n", mt); continue; }

        VkCommandBufferBeginInfo bbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        CK(vkBeginCommandBuffer(cmd, &bbi));
        VkBufferCopy reg{0, 0, bytes};
        vkCmdCopyBuffer(cmd, bufs[0], bufs[1], 1, &reg);
        CK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;

        // warm-up: allocates and brings the heap's pages in
        CK(vkQueueSubmit(queue, 1, &si, fen)); CK(vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX));
        CK(vkResetFences(dev, 1, &fen));

        const int ITERS = 30;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < ITERS; ++i) {
            CK(vkQueueSubmit(queue, 1, &si, fen));
            CK(vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX));
            CK(vkResetFences(dev, 1, &fen));
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double bw = (double) bytes * 2 * ITERS / sec / 1e9;
        printf("  type %u [heap %u %-12s] 1 GiB copy x%d -> %.1f GB/s\n", mt, t.heapIndex,
               (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "device-local" : "host",
               ITERS, bw);
        for (int k = 0; k < 2; ++k) { vkDestroyBuffer(dev, bufs[k], nullptr); vkFreeMemory(dev, mems[k], nullptr); }
    }
    return 0;
}
